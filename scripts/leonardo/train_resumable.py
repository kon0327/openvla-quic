"""Resumable QuIC adapter training for Slurm time limits, on top of upstream quic_petf.

Same algorithm and checks as upstream `quic_petf.tuning.train` (openvla-quic@7d06820; the
training code is unchanged since abe50df), plus what a long job needs:
  * atomic checkpoints (adapter tensors, initial tensors, AdamW state, Python/NumPy/Torch/CUDA
    RNG states, data-loader position, host validation) every N steps / M minutes, verified by
    SHA-256 on load, keeping the last K;
  * SIGUSR1/SIGTERM (Slurm --signal, scancel, time limit) -> checkpoint after the current
    optimizer step and exit 75 so the batch script can submit the next segment;
  * a strict contract: config, data manifest, upstream code, this file and torch version must
    match the checkpoint, otherwise resuming is refused;
  * metrics.jsonl lines also record the dataset indices of each step, so that the data order of
    an interrupted run can be compared with an uninterrupted one.
Upstream `train` saves only at the end; this should move upstream as `train --resume`.

Additions for the A1/A3/A9 ablation study (2026-11-19, all optional / default off):
  * host.center_crop: true trains on the same deterministic 0.9-area TF center crop that
    OpenVLAQuICPolicy.predict applies at inference (upstream rejects crop in training; the
    finetuned LIBERO hosts are evaluated with crop), and records center_crop in the adapter;
  * --validate-every-steps / --validate-stride: periodic teacher-forced validation on a fixed
    strided subset of the validation split (validation.jsonl), RNG-neutral for training;
  * --study FILE: placement/profile description stored in the adapter metadata and contract;
  * per-step wall time and CUDA peak memory in metrics.jsonl / result.json.

Additions for the base-host study quic-b (2026-11-20, all optional / default off):
  * study["peft"] = {"method": "head"} is the head-only control: frozen host, only host.action_head
    trains (LoRA code path and artifact format with no targets; requires an action head).
  * study["peft"] = {"method": "lora", "rank", "alpha", "targets": [...]} trains a LoRA reference
    (lora_adapter.py next to this file; config "targets" must then be empty) with the same data,
    optimizer, checks, checkpoints and validation as QuIC; default method is QuIC as before;
  * --export-steps S1,S2,...: adapter artifacts at those optimizer steps (train/milestones/step-N/adapter),
    evaluable like the final adapter;
  * --lr-schedule constant|cosine, --warmup-steps, --min-lr-ratio (the LR is a pure function of the step,
    so resuming needs no scheduler state);
  * metrics.jsonl also records the learning rate, the pre-clip gradient norm and the training
    action-token accuracy (token policies).

Addition 2026-12-01 (quic-b plan 9.6.6, optional / default off):
  * --head-learning-rate LR: the action head (host.action_head, initialised from scratch) gets its own
    base LR in a second AdamW parameter group; the adapters (QuIC or LoRA) keep training.learning_rate.
    The LR schedule factor applies to both groups, gradient clipping stays joint (one norm, max 1.0).
    The value is part of the run contract; without the option the optimizer has one group as before.

Addition 2026-12-03 (quic-b plan 9.6.8, optional / default off):
  * --clip-per-group (needs --head-learning-rate): the adapters and the action head are clipped separately,
    each group to max norm 1.0, so a large head gradient no longer shrinks the adapter step. Part of the run
    contract; without the option clipping stays joint and bitwise unchanged.
  * runs with --head-learning-rate also log the pre-clip gradient norms of both groups (body_grad_norm,
    head_grad_norm) in metrics.jsonl; grad_norm stays the joint pre-clip norm.

Exit codes: 0 training complete (result.json written), 75 checkpointed and needs another
segment, 86 test-only simulated crash (--crash-at-step), 1 error.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import sys
import time

EXIT_CONTINUE = 75
EXIT_SIMULATED_CRASH = 86
STATE_FORMAT = "quic-resumable/v1"
stop_signal = None


def request_stop(signum, frame):
    global stop_signal
    stop_signal = signal.Signals(signum).name
    print(f"{utc()} received {stop_signal}; checkpoint after the current optimizer step", flush=True)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical_sha256(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode()).hexdigest()


def replace_json(path, document):
    """Atomic write that tolerates a stale temporary file left by a killed process."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, sort_keys=True, indent=2, allow_nan=False, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl(path, document):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(document, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class RecordingDataset:
    """Delegates to the upstream dataset and remembers which indices were loaded."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.seen = []

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        self.seen.append(int(index))
        return self.dataset[index]

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


def save_checkpoint(state_dir, step, payload, keep):
    import torch
    from quic_petf.artifacts import sha256_file
    final = state_dir / f"step-{step:07d}.pt"
    temporary = state_dir / f".step-{step:07d}.pt.tmp"
    started = time.monotonic()
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, final)
    digest = sha256_file(final)
    replace_json(state_dir / "latest.json", {"format": STATE_FORMAT, "step": step, "file": final.name,
                                             "sha256": digest, "bytes": final.stat().st_size, "saved_utc": utc()})
    for old in sorted(state_dir.glob("step-*.pt"))[:-keep]:
        old.unlink()
    print(f"{utc()} checkpoint step {step}: {final.name} {final.stat().st_size} B "
          f"in {time.monotonic() - started:.2f} s sha256={digest[:12]}", flush=True)
    return {"file": final.name, "sha256": digest}


def load_checkpoint(state_dir):
    import torch
    from quic_petf.artifacts import sha256_file
    latest = json.loads((state_dir / "latest.json").read_text())
    if latest.get("format") != STATE_FORMAT:
        raise ValueError(f"Unknown checkpoint format {latest.get('format')}")
    path = state_dir / latest["file"]
    if sha256_file(path) != latest["sha256"]:
        raise ValueError(f"Checkpoint {path} does not match its recorded SHA-256")
    payload = torch.load(path, map_location="cpu")
    if payload["step"] != latest["step"] or payload["format"] != STATE_FORMAT:
        raise ValueError("Checkpoint content disagrees with latest.json")
    return payload, latest


def install_center_crop(processor):
    """Training images get the inference crop of quic_petf.host.OpenVLAQuICPolicy.predict, verbatim."""
    import numpy as np
    from PIL import Image
    from quic_petf.host import disable_tensorflow_gpu
    from quic_petf.preprocessing import crop_and_resize
    disable_tensorflow_gpu()
    import tensorflow as tf
    original = processor.image_processor.apply_transform

    def apply_transform(image):
        values = tf.image.convert_image_dtype(tf.convert_to_tensor(np.array(image.convert("RGB"))), tf.float32)
        values = crop_and_resize(values, 0.9, 1)
        image = Image.fromarray(tf.image.convert_image_dtype(tf.clip_by_value(values, 0, 1), tf.uint8,
                                                             saturate=True).numpy())
        return original(image)

    processor.image_processor.apply_transform = apply_transform


def learning_rate_factor(step, max_steps, schedule, warmup_steps, min_lr_ratio):
    """Multiplier of the base LR for optimizer step `step` (1-based); stateless, hence resumable."""
    import math
    if warmup_steps and step <= warmup_steps:
        return step / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def gradient_norm(parameters):
    """L2 norm of the gradients of `parameters`, computed like clip_grad_norm_ (norm of per-tensor norms)."""
    import torch
    norms = [torch.linalg.vector_norm(p.grad.detach(), 2.0).float() for p in parameters]
    return float(torch.linalg.vector_norm(torch.stack(norms), 2.0))


def lora_targets(peft, inventory):
    """Validate LoRA target names against the real module inventory, as explicit_targets does for QuIC."""
    lookup = {row["name"]: row for row in inventory}
    names = peft.get("targets")
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("peft.targets must be a nonempty list of distinct module names")
    for name in names:
        row = lookup.get(name)
        if row is None or not row.get("used_in_policy", True):
            raise ValueError(f"LoRA target is absent or does not contribute to policy outputs: {name}")
        if row["type"] != "Linear":
            raise ValueError(f"LoRA targets must be Linear layers: {name} is {row['type']}")
    rank, alpha = peft.get("rank"), peft.get("alpha")
    if type(rank) is not int or rank < 1 or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("peft.rank must be a positive integer and peft.alpha positive")
    count = sum(rank * (lookup[n]["in_features"] + lookup[n]["out_features"]) for n in names)
    return names, rank, float(alpha), count


def train(config_path, output, state_dir, *, fit_action_normalization, every_steps, every_minutes, keep,
          crash_at_step, deterministic, sdpa_math, validate_every=0, validate_stride=1, study_path=None,
          export_steps=(), lr_schedule="constant", warmup_steps=0, min_lr_ratio=0.0, fast_compound=False,
          head_learning_rate=None, clip_per_group=False):
    import numpy as np
    import torch
    import quic_petf.tuning as upstream
    from quic_petf_vla import QuICLinear, QuICConv2d, disabled_adapters
    from quic_petf.artifacts import sha256_file, write_json
    from quic_petf.configuration import explicit_targets, load_config
    from quic_petf.data import EpisodeDataset, fit_statistics, read_manifest
    from quic_petf.host import checkpoint_identity, layer_inventory, load_host, enable_gradient_checkpointing, text_hidden_size
    from quic_petf.tuning import make_loader, move_batch, training_settings, validate

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The standalone adapter trainer currently supports a single process/device")
    if deterministic:
        # Not upstream behaviour: makes reruns and resumed runs bitwise comparable. warn_only lists
        # any op without a deterministic implementation instead of failing.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    if sdpa_math:
        # The flash / memory-efficient SDPA backward accumulates dQ non-deterministically
        # (DETERMINISM.md); the math backend makes training steps bitwise reproducible.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    config = copy.deepcopy(load_config(config_path))
    settings = training_settings(config)
    host = config["host"]
    if host.get("prompt_style", "modern") != "modern":
        raise ValueError("This trainer uses the modern prompt")
    center_crop = bool(host.get("center_crop", False))
    study = json.loads(Path(study_path).read_text()) if study_path else None
    peft = dict((study or {}).get("peft") or {"method": "quic"})
    method = peft.get("method", "quic")
    if method not in ("quic", "lora", "head"):
        raise ValueError(f"Unknown peft.method {method!r}")
    if method == "head" and host.get("action_head") is None:
        raise ValueError("The head-only control requires host.action_head")
    lora = None
    if method in ("lora", "head"):
        import lora_adapter as lora   # bound next to this file (/opt/run) by the batch script
        if config.get("targets"):
            raise ValueError("LoRA runs take their targets from study peft.targets; config targets must be empty")
    implementation = None
    if fast_compound:
        if method != "quic":
            raise ValueError("--fast-compound applies to QuIC adapters only")
        import fast_compound as fast   # bound next to this file (/opt/run) by the batch script
        implementation = {**fast.install(), "fast_compound_sha256": sha256_file(fast.__file__)}
    export_steps = sorted({int(s) for s in export_steps if 0 < int(s) < settings["max_steps"]})
    if lr_schedule not in ("constant", "cosine") or warmup_steps < 0 or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("Invalid learning-rate schedule")
    if head_learning_rate is not None:
        if not head_learning_rate > 0:
            raise ValueError("--head-learning-rate must be positive")
        if host.get("action_head") is None or method == "head":
            raise ValueError("--head-learning-rate needs host.action_head and adapters (method quic or lora)")
    if clip_per_group and head_learning_rate is None:
        raise ValueError("--clip-per-group needs --head-learning-rate (two parameter groups)")
    output, state_dir = Path(output).resolve(), Path(state_dir).resolve()
    if (output / "result.json").exists():
        print("Training already complete (result.json exists); nothing to do", flush=True)
        return json.loads((output / "result.json").read_text())

    random.seed(settings["seed"])
    np.random.seed(settings["seed"] % 2**32)
    torch.manual_seed(settings["seed"])
    path, manifest = read_manifest(config["data"]["manifest"])
    contract = {"config_sha256": canonical_sha256(config), "fit_action_normalization": fit_action_normalization,
                "data_manifest_sha256": sha256_file(path), "upstream_tuning_sha256": sha256_file(upstream.__file__),
                "trainer_sha256": sha256_file(__file__), "torch": torch.__version__,
                "deterministic": deterministic, "sdpa_math": sdpa_math}
    if center_crop or validate_every or study is not None:   # keeps pilot-run contracts unchanged
        contract.update(train_center_crop=center_crop, validate_every=validate_every,
                        validate_stride=validate_stride, study_sha256=canonical_sha256(study) if study else None)
    if method != "quic" or export_steps or lr_schedule != "constant" or warmup_steps or implementation:
        contract.update(method=method, export_steps=export_steps, lr_schedule=lr_schedule, warmup_steps=warmup_steps,
                        min_lr_ratio=min_lr_ratio, lora_module_sha256=sha256_file(lora.__file__) if lora else None,
                        implementation=implementation)
    if head_learning_rate is not None:   # keeps contracts of single-LR runs unchanged
        contract.update(head_learning_rate=head_learning_rate)
    if clip_per_group:   # keeps contracts of joint-clipping runs unchanged
        contract.update(clip_per_group=True)
    resume = (state_dir / "latest.json").exists()
    checkpoint = None
    if resume:
        checkpoint, latest = load_checkpoint(state_dir)
        changed = {k: (checkpoint["contract"].get(k), v) for k, v in contract.items() if checkpoint["contract"].get(k) != v}
        if changed:
            raise ValueError(f"Refusing to resume, run contract changed: {changed}")
        if not output.is_dir():
            raise ValueError(f"Checkpoint exists but output {output} is missing")
        for stale in state_dir.glob(".step-*.tmp"):
            stale.unlink()
    elif output.exists():
        raise ValueError(f"{output} exists without a checkpoint in {state_dir}; refusing to overwrite")
    segments_path = output / "segments.jsonl"
    segment = 1
    if resume:
        segment = 1 + sum(1 for line in segments_path.read_text().splitlines() if json.loads(line)["event"] == "start")

    inventory, _ = layer_inventory(host)
    if method == "quic":
        targets = explicit_targets(config["targets"], inventory)
        count = sum((1 if cfg.share_across_blocks else cfg.block_count) *
                    (cfg.base_size * (cfg.base_size - 1) // 2 if cfg.orthogonal else cfg.base_size**2)
                    for name, target in targets.items() for cfg in [target.resolve(next(
                        row["out_features"] for row in inventory if row["name"] == name))])
    elif method == "head":
        lora_names, lora_rank, lora_alpha, count = [], None, None, 0
    else:
        lora_names, lora_rank, lora_alpha, count = lora_targets(peft, inventory)
    head_spec = host.get("action_head")
    head_count = 0
    if head_spec is not None:
        hidden_size = text_hidden_size(inventory)
        head_count = (hidden_size + 1) * head_spec["hidden_dim"] + (head_spec["hidden_dim"] + 1) * head_spec["horizon"] * 7
    if count + head_count > settings["max_trainable_parameters"]:
        raise ValueError("Adapter parameter budget exceeded before loading model weights")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        state_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(segments_path, {"event": "start", "segment": segment, "utc": utc(), "host": socket.gethostname(),
                                 "job": os.environ.get("SLURM_JOB_ID"), "resumed_from": latest if resume else None})
    normalization = None
    if fit_action_normalization:
        stats = fit_statistics(path, manifest)
        normalization = {"unnorm_key": host["unnorm_key"], "action_statistics": stats, "mode": "train-q99"}
        normalization["sha256"] = canonical_sha256(normalization)
        host["action_normalization"] = {host["unnorm_key"]: {"action": stats}}
        host["normalization_contract_sha256"] = normalization["sha256"]
        if not resume:
            write_json(output / "fitted-action-normalization.json", normalization)
    identity = checkpoint_identity(host)
    model, processor, runtime = load_host(host, training=True)
    if center_crop:
        install_center_crop(processor)
    device = host.get("device", "cuda:0")
    stats = model.norm_stats[host["unnorm_key"]]["action"]
    if normalization is None:
        normalization = {"unnorm_key": host["unnorm_key"], "action_statistics": stats, "mode": "host"}
        normalization["sha256"] = canonical_sha256(normalization)
    if resume and checkpoint["normalization_sha256"] != normalization["sha256"]:
        raise ValueError("Action normalization differs from the checkpointed run")
    train_ds = RecordingDataset(EpisodeDataset(path, manifest, "train", processor, stats, action_head=head_spec))
    val_ds = EpisodeDataset(path, manifest, "validation", processor, stats, action_head=head_spec)
    loader = make_loader(train_ds, processor, settings["batch_size"], shuffle=True, seed=settings["seed"])
    val_loader = make_loader(val_ds, processor, settings["batch_size"])
    periodic_loader = None
    if validate_every:
        from torch.utils.data import Subset
        subset = Subset(val_ds, range(0, len(val_ds), validate_stride))
        # make_loader picks the chunk collator from dataset.action_head, which Subset does not forward.
        subset.action_head = getattr(val_ds, "action_head", None)
        periodic_loader = make_loader(subset, processor, settings["batch_size"])
    if not resume:
        write_json(output / "config.json", config)
        write_json(output / "data-manifest.json", manifest)
        write_json(output / "normalization.json", normalization)
        write_json(output / "host-identity.json", identity)
    sample = move_batch(next(iter(val_loader)), device, model.dtype)

    def adapter_metadata():
        if method == "head":
            description = {"method": "head", "placement": (study or {}).get("placement")}
        elif method == "lora":
            description = {"method": "lora", "rank": lora_rank, "alpha": lora_alpha,
                           "placement": (study or {}).get("placement"), "regions": (study or {}).get("regions")}
        elif study is None:
            description = {"method": "quic", "adapter": {"profile": "custom"}}
        else:
            description = {"method": "quic", "placement": study.get("placement"),
                           "adapter": {"profile": study.get("profile")}, "regions": study.get("regions")}
        metadata = {"normalization_contract": normalization, "split_manifest_id": sha256_file(path),
                    "preprocessing": {"prompt_style": "modern", "center_crop": center_crop},
                    "peft": description, "training": settings, "source": manifest.get("source", {})}
        if implementation:   # the policy server applies the same compound implementation (serve_uds.py)
            metadata["implementation"] = implementation
        return metadata

    def reference():
        model.eval()
        with torch.inference_mode():
            result = model(**sample, use_cache=False)
            if head_spec is not None:
                return result.actions.float().cpu()
            logits = result.logits[:, -sample["labels"].shape[1]:-1]
            return logits[sample["labels"][:, 1:] != -100].float().cpu()

    baseline_reference = reference()
    if method == "quic":
        selection = model.enable_quic(targets)
        parameters = model.adaptation_parameters()
        disabled = disabled_adapters
    else:
        selection = lora.inject_lora(model, lora_names, lora_rank, lora_alpha, seed=settings["seed"],
                                     allow_empty=method == "head")
        parameters = lora.lora_parameters(model)
        if model.action_head is not None:
            model.action_head.requires_grad_(True)
            parameters += list(model.action_head.parameters())
        disabled = lora.disabled
    if not torch.equal(reference(), baseline_reference):
        raise ValueError(f"{method} initialization changed host action-token logits")
    del baseline_reference
    if {id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in parameters}:
        raise ValueError("Optimizer selection differs from the adapters plus optional action head")
    if resume:
        initial = checkpoint["initial_parameters"]
        if [tuple(t.shape) for t in initial] != [tuple(p.shape) for p in parameters]:
            raise ValueError("Checkpoint adapter shapes differ from the configured targets")
    else:
        initial = [parameter.detach().cpu().clone() for parameter in parameters]
    if settings["gradient_checkpointing"]:
        gradient_checkpointing = enable_gradient_checkpointing(model)
        if not resume:
            write_json(output / "gradient-checkpointing.json", gradient_checkpointing)
    if resume:
        baseline = checkpoint["baseline_validation"]
    else:
        with disabled(model):
            baseline = validate(model, val_loader, device=device, max_batches=settings["validation_batches"],
                                description="Host validation")
    if head_learning_rate is None:
        optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], weight_decay=0.0)
        group_base_rates = [settings["learning_rate"]]
    else:
        head_ids = {id(p) for p in model.action_head.parameters()}
        body = [p for p in parameters if id(p) not in head_ids]
        head = [p for p in parameters if id(p) in head_ids]
        if not body or len(head) != len(head_ids):
            raise ValueError("Separate head LR needs trainable adapters and every action-head parameter")
        optimizer = torch.optim.AdamW([{"params": body, "lr": settings["learning_rate"]},
                                       {"params": head, "lr": head_learning_rate}], weight_decay=0.0)
        group_base_rates = [settings["learning_rate"], head_learning_rate]

    metrics_path = output / "metrics.jsonl"
    if resume:
        done = checkpoint["step"]
        with torch.no_grad():
            for parameter, saved in zip(parameters, checkpoint["parameters"]):
                if parameter.shape != saved.shape or parameter.dtype != saved.dtype:
                    raise ValueError("Checkpoint tensor shape/dtype mismatch")
                parameter.copy_(saved.to(parameter.device))
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng = checkpoint["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        position = checkpoint["loader"]
        epoch_start = position["epoch_start_generator"]
        loader.generator.set_state(epoch_start)
        iterator = iter(loader)
        for _ in range(position["batches_in_epoch"]):
            iterator._next_index()   # advance the sampler without loading samples (torch DataLoader internals)
        epochs, in_epoch = position["epochs"], position["batches_in_epoch"]
        kept = [line for line in metrics_path.read_text().splitlines() if json.loads(line)["optimizer_step"] <= done]
        if len(kept) != done:
            raise ValueError(f"metrics.jsonl has {len(kept)} lines up to step {done}")
        temporary = metrics_path.with_name(metrics_path.name + ".tmp")
        temporary.write_text("".join(line + "\n" for line in kept))
        os.replace(temporary, metrics_path)   # steps after the checkpoint are recomputed
        validation_path = output / "validation.jsonl"
        if validation_path.exists():
            kept = [line for line in validation_path.read_text().splitlines()
                    if json.loads(line)["optimizer_step"] <= done]
            temporary = validation_path.with_name(validation_path.name + ".tmp")
            temporary.write_text("".join(line + "\n" for line in kept))
            os.replace(temporary, validation_path)
        print(f"{utc()} resumed segment {segment} from step {done} ({latest['file']}), "
              f"epoch {epochs} batch {in_epoch}", flush=True)
    else:
        done = 0
        epoch_start = loader.generator.get_state()
        iterator = iter(loader)
        epochs, in_epoch = 1, 0

    def payload(step):
        return {"format": STATE_FORMAT, "contract": contract, "step": step, "segment": segment, "saved_utc": utc(),
                "parameters": [p.detach().cpu().clone() for p in parameters], "initial_parameters": initial,
                "optimizer": optimizer.state_dict(),
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all()},
                "loader": {"epochs": epochs, "batches_in_epoch": in_epoch, "epoch_start_generator": epoch_start},
                "baseline_validation": baseline, "normalization_sha256": normalization["sha256"]}

    base_learning_rate = settings["learning_rate"]
    milestones = []

    def save_adapter(directory, metadata):
        if method == "quic":
            model.save_quic_adapter(directory, identity, metadata=metadata)
        else:
            lora.save_lora(model, directory, identity, metadata=metadata)
        return sha256_file(Path(directory) / "adapter.json")

    def export_milestone(step):
        import shutil
        final_dir = output / "milestones" / f"step-{step:07d}"
        if (final_dir / "adapter" / "adapter.json").exists():   # exported before an interruption
            print(f"{utc()} milestone {step} already exported", flush=True)
            return
        temporary = output / "milestones" / f".step-{step:07d}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        digest = save_adapter(temporary / "adapter", {**adapter_metadata(), "milestone_step": step})
        replace_json(temporary / "milestone.json", {"optimizer_step": step, "segment": segment, "utc": utc(),
                                                    "adapter_json_sha256": digest})
        os.replace(temporary, final_dir)
        milestones.append({"optimizer_step": step, "adapter": str(final_dir / "adapter")})
        print(f"{utc()} milestone adapter step {step}: {final_dir}", flush=True)

    last_save, segment_start, step = time.monotonic(), time.monotonic(), done
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    with metrics_path.open("a", buffering=1) as metrics:
        for step in range(done + 1, settings["max_steps"] + 1):
            step_start = time.monotonic()
            model.train()
            model.vision_backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            correct = supervised = 0
            train_ds.seen.clear()
            for _ in range(settings["gradient_accumulation_steps"]):
                try:
                    raw = next(iterator)
                except StopIteration:
                    epoch_start = loader.generator.get_state()
                    iterator = iter(loader)
                    epochs, in_epoch = epochs + 1, 0
                    raw = next(iterator)
                in_epoch += 1
                batch = move_batch(raw, device, model.dtype)
                result = model(**batch, use_cache=False)
                loss = result.loss
                if loss is None or not torch.isfinite(loss):
                    raise ValueError("Training produced a missing or nonfinite loss")
                if head_spec is None:   # training action-token accuracy, as validate() computes it
                    with torch.no_grad():
                        labels = batch["labels"][:, 1:]
                        mask = labels != -100
                        predicted = result.logits[:, -batch["labels"].shape[1]:-1][mask].argmax(-1)
                        correct += int((predicted == labels[mask]).sum())
                        supervised += int(mask.sum())
                del result
                losses.append(float(loss.detach()))
                (loss / settings["gradient_accumulation_steps"]).backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                raise ValueError("A targeted adapter has a missing or nonfinite gradient")
            group_norms = None
            if clip_per_group:
                group_norms = [float(torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True))
                               for group in optimizer.param_groups]
                grad_norm = sum(n * n for n in group_norms) ** 0.5
            else:
                if head_learning_rate is not None:   # read-only: the joint clip below sees the same gradients
                    group_norms = [gradient_norm(group["params"]) for group in optimizer.param_groups]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
            factor = learning_rate_factor(step, settings["max_steps"], lr_schedule, warmup_steps, min_lr_ratio)
            current_lr = base_learning_rate * factor   # single group: rate * factor == current_lr, as before
            for group, rate in zip(optimizer.param_groups, group_base_rates):
                group["lr"] = rate * factor
            optimizer.step()
            value = sum(losses) / len(losses)
            record = {"optimizer_step": step, "training_loss": value, "samples": list(train_ds.seen),
                      "segment": segment, "step_seconds": round(time.monotonic() - step_start, 4),
                      "learning_rate": current_lr, "grad_norm": round(grad_norm, 6)}
            if head_learning_rate is not None:
                record["head_learning_rate"] = head_learning_rate * factor
                record["body_grad_norm"], record["head_grad_norm"] = (round(n, 6) for n in group_norms)
            if supervised:
                record["training_token_accuracy"] = round(correct / supervised, 6)
            metrics.write(json.dumps(record) + "\n")
            if step in export_steps:
                export_milestone(step)
            if validate_every and step % validate_every == 0 and step < settings["max_steps"]:
                started = time.monotonic()
                periodic = validate(model, periodic_loader, device=device, max_batches=len(periodic_loader),
                                    description=f"Validation step {step}")
                append_jsonl(output / "validation.jsonl", {"optimizer_step": step, "segment": segment, **periodic,
                                                           "seconds": round(time.monotonic() - started, 1)})
                if "action_token_accuracy" in periodic:
                    print(f"{utc()} validation step {step}: CE {periodic['action_token_cross_entropy']:.4f} "
                          f"acc {periodic['action_token_accuracy']:.4f}", flush=True)
                else:   # mlp_chunk readout: validate_chunks reports the normalized L1 error
                    print(f"{utc()} validation step {step}: normalized L1 {periodic['normalized_l1']:.4f}", flush=True)
            if step % 25 == 0:
                peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.startswith("cuda") else 0.0
                print(f"{utc()} step {step}/{settings['max_steps']} loss {value:.4f} "
                      f"({(time.monotonic() - segment_start) / (step - done):.3f} s/step this segment, "
                      f"peak {peak:.1f} GiB)", flush=True)
            if crash_at_step == step and segment == 1:
                print(f"{utc()} TEST: simulated crash at step {step} without checkpoint", flush=True)
                os._exit(EXIT_SIMULATED_CRASH)
            due = (step % every_steps == 0 or time.monotonic() - last_save >= every_minutes * 60
                   or step == settings["max_steps"])
            if due or stop_signal:
                saved = save_checkpoint(state_dir, step, payload(step), keep)
                last_save = time.monotonic()
            if stop_signal and step < settings["max_steps"]:
                append_jsonl(segments_path, {"event": "end", "segment": segment, "utc": utc(), "reason": stop_signal,
                                             "first_step": done + 1, "last_step": step, "checkpoint": saved})
                return None

    # Finalization as upstream. A killed earlier finalization leaves no result.json; redo it.
    import shutil
    for partial in ("adapter", "processor"):
        if (output / partial).exists():
            shutil.rmtree(output / partial)
    if any(torch.equal(before, after.detach().cpu()) for before, after in zip(initial, parameters)):
        raise ValueError(f"A targeted {method} tensor did not update")
    final = validate(model, val_loader, device=device, max_batches=settings["validation_batches"], description="Adapter validation")
    learned = reference()
    save_adapter(output / "adapter", adapter_metadata())
    if center_crop:   # drop the instance override so the saved processor is the plain host processor
        del processor.image_processor.apply_transform
    processor.save_pretrained(output / "processor")
    del optimizer, parameters
    if method == "quic":
        for name, module in list(model.named_modules()):
            if isinstance(module, (QuICLinear, QuICConv2d)):
                parent, _, child = name.rpartition(".")
                setattr(model.get_submodule(parent) if parent else model, child, module.base_layer)
    else:
        lora.unwrap(model)
    if model.action_head is not None:
        with torch.no_grad():
            for parameter in model.action_head.parameters():
                parameter.zero_()
    merged_error = None
    if method == "quic":
        model.load_quic_adapter(output / "adapter", identity)
    else:
        lora.load_lora(model, output / "adapter", identity)
    if not torch.equal(reference(), learned):
        raise ValueError("Serialized adapter reload changed action-token logits")
    if method in ("lora", "head"):   # the policy server merges W + s*B*A; record how far that is from training
        lora.merge(model)
        merged_error = float((reference() - learned).abs().max())
    segments = segment
    result = {"status": "completed", "optimizer_steps": settings["max_steps"], "trainable_parameters": count + head_count,
              "action_head_parameters": head_count, "model_variant": {"action_head": head_spec},
              "baseline_validation": baseline, "adapter_validation": final, "host_identity": identity,
              "normalization_contract": normalization, "target_manifest": selection, "runtime": runtime,
              "identity_logit_max_absolute_error": 0.0, "reload_logit_max_absolute_error": 0.0,
              "adapter_path": str(output / "adapter"),
              "study": study, "train_center_crop": center_crop,
              "cuda_peak_memory_gib_last_segment": (round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                                                    if device.startswith("cuda") else None),
              "method": method, "merged_logit_max_absolute_error": merged_error, "implementation": implementation,
              "gradient_clipping": {"max_norm": 1.0, "per_group": clip_per_group},
              "learning_rate_schedule": {"base": base_learning_rate, "head_base": head_learning_rate, "schedule": lr_schedule,
                                         "warmup_steps": warmup_steps, "min_lr_ratio": min_lr_ratio},
              "milestones": sorted(str(p.parent) for p in (output / "milestones").glob("step-*/adapter/adapter.json")),
              "resumable": {"format": STATE_FORMAT, "segments": segments, "contract": contract}}
    append_jsonl(segments_path, {"event": "end", "segment": segment, "utc": utc(), "reason": "completed",
                                 "first_step": done + 1, "last_step": step})
    write_json(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Run artifacts (created by the first segment)")
    parser.add_argument("--state", type=Path, required=True, help="Checkpoint directory")
    parser.add_argument("--fit-action-normalization", action="store_true")
    parser.add_argument("--checkpoint-every-steps", type=int, default=100)
    parser.add_argument("--checkpoint-every-minutes", type=float, default=10.0)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--crash-at-step", type=int, help="TEST ONLY: exit 86 at this step in segment 1, no checkpoint")
    parser.add_argument("--pid-file", type=Path, help="Write the trainer PID here (host PID namespace)")
    parser.add_argument("--deterministic", action="store_true",
                        help="torch deterministic algorithms + fixed cuBLAS workspace (alone not sufficient)")
    parser.add_argument("--sdpa-math", action="store_true",
                        help="math SDPA backend only: bitwise reproducible steps (see DETERMINISM.md)")
    parser.add_argument("--validate-every-steps", type=int, default=0,
                        help="Teacher-forced validation every N optimizer steps on a strided subset (0 = off)")
    parser.add_argument("--validate-stride", type=int, default=1, help="Every S-th validation frame for periodic checks")
    parser.add_argument("--study", type=Path, help="JSON with placement/profile/regions stored in adapter metadata")
    parser.add_argument("--export-steps", default="",
                        help="Comma-separated optimizer steps at which adapter artifacts are exported")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup (0 = none)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.0, help="Final LR / base LR of the cosine schedule")
    parser.add_argument("--head-learning-rate", type=float,
                        help="Separate base LR of the action head (second AdamW group); default: training LR")
    parser.add_argument("--clip-per-group", action="store_true",
                        help="Clip adapters and action head separately (max norm 1.0 each); needs --head-learning-rate")
    parser.add_argument("--fast-compound", action="store_true",
                        help="Explicit block-diagonal compound application (fast_compound.py next to this file)")
    args = parser.parse_args()
    if args.checkpoint_every_steps < 1 or args.keep < 1 or args.validate_every_steps < 0 or args.validate_stride < 1:
        parser.error("--checkpoint-every-steps, --keep and --validate-stride must be positive")
    try:
        export_steps = [int(s) for s in args.export_steps.split(",") if s.strip()]
    except ValueError:
        parser.error("--export-steps must be comma-separated integers")
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # must precede the first cuBLAS handle
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if args.pid_file:
        args.pid_file.write_text(f"{os.getpid()}\n")
    result = train(args.config, args.output, args.state, fit_action_normalization=args.fit_action_normalization,
                   every_steps=args.checkpoint_every_steps, every_minutes=args.checkpoint_every_minutes,
                   keep=args.keep, crash_at_step=args.crash_at_step, deterministic=args.deterministic,
                   sdpa_math=args.sdpa_math, validate_every=args.validate_every_steps,
                   validate_stride=args.validate_stride, study_path=args.study, export_steps=export_steps,
                   lr_schedule=args.lr_schedule, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
                   fast_compound=args.fast_compound, head_learning_rate=args.head_learning_rate,
                   clip_per_group=args.clip_per_group)
    if result is None:
        print("QUIC TRAINING SEGMENT CHECKPOINTED", flush=True)
        sys.exit(EXIT_CONTINUE)
    print("QUIC TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
