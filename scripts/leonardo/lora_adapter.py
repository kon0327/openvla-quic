"""Minimal LoRA for OpenVLA linear layers: the R-match reference of the QuIC base-host study (quic-b).

Same parameterization as OpenVLA's vla-scripts/finetune.py, which uses PEFT
LoraConfig(r, lora_alpha=min(r, 16), lora_dropout=0.0, init_lora_weights="gaussian",
target_modules="all-linear"): A ~ N(0, 1/r), B = 0, y = W x + b + (alpha / r) * B A x.
Implemented here because the policy image does not contain `peft`. Differences from PEFT, by design:
  * adapter tensors are float32 (PEFT casts them to the bf16 host dtype); the products run in the
    activation dtype, as the QuIC adapters do;
  * A is drawn from a dedicated CPU generator seeded by the caller, so initialization does not depend
    on, or consume, the global RNG used by data loading;
  * dropout is not implemented (OpenVLA's default is 0.0).

Artifact (one directory, never overwritten):
  adapter.json        format lora-adapter/v1, host_identity, metadata, lora settings, target manifest,
                      SHA-256 of the tensor file (and of the optional chunk head)
  lora.safetensors    "<module>.lora_A" [r, in] and "<module>.lora_B" [out, r], float32
  action_head.safetensors  only for a trained mlp_chunk readout (trained in full, like QuIC runs)
adapter.json uses the same host_identity / metadata keys as QuIC artifacts, so quic_petf.runtime.adapter_host
restores prompt style, crop and the fitted normalization for it as well. The trainer verifies the unmerged
reload bitwise and records how far a merged copy is; the policy server serves the unmerged update.
"""
import contextlib
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

FORMAT = "lora-adapter/v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class LoRALinear(nn.Module):
    """y = base(x) + scaling * B(A(x)); exact identity at initialization because B = 0."""

    def __init__(self, base_layer, rank, alpha, generator):
        super().__init__()
        if type(base_layer) is not nn.Linear or not base_layer.weight.dtype.is_floating_point:
            raise ValueError("LoRA targets must be plain floating-point torch.nn.Linear layers")
        if type(rank) is not int or rank < 1 or not alpha > 0:
            raise ValueError("LoRA rank must be a positive integer and alpha positive")
        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)
        self.in_features, self.out_features = base_layer.in_features, base_layer.out_features
        self.rank, self.alpha, self.scaling = rank, float(alpha), float(alpha) / rank
        device = base_layer.weight.device
        initial = torch.empty(rank, self.in_features, dtype=torch.float32)
        initial.normal_(mean=0.0, std=1.0 / rank, generator=generator)
        self.lora_A = nn.Parameter(initial.to(device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=device))
        self.enabled = True

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, values):
        result = self.base_layer(values)
        if not self.enabled:
            return result
        delta = F.linear(F.linear(values, self.lora_A.to(values.dtype)), self.lora_B.to(values.dtype))
        return result + delta * self.scaling

    @torch.no_grad()
    def merged_linear(self):
        weight = self.base_layer.weight
        merged = nn.Linear(self.in_features, self.out_features, bias=self.base_layer.bias is not None,
                           device=weight.device, dtype=weight.dtype)
        update = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_((weight.float() + update).to(weight.dtype))
        if self.base_layer.bias is not None:
            merged.bias.copy_(self.base_layer.bias)
        merged.requires_grad_(False)
        merged.train(self.training)
        return merged


def _replace(model, name, module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def inject_lora(model, names, rank, alpha, seed, *, allow_empty=False):
    """Freeze the whole model, wrap the named Linear layers; returns the target manifest.

    allow_empty=True (head-only control: frozen host, only the chunk action head trains) wraps nothing.
    """
    if (not names and not allow_empty) or len(set(names)) != len(names):
        raise ValueError("LoRA targets must be a nonempty list of distinct module names")
    if any(name.startswith("action_head.") for name in names):
        raise ValueError("The optional action head is trained in full and cannot be a LoRA target")
    model.requires_grad_(False)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    manifest = []
    for name in names:   # caller order is the initialization order
        layer = model.get_submodule(name)
        wrapper = LoRALinear(layer, rank, alpha, generator)
        _replace(model, name, wrapper)
        manifest.append({"name": name, "in_features": wrapper.in_features, "out_features": wrapper.out_features,
                         "rank": rank, "alpha": wrapper.alpha, "bias": layer.bias is not None,
                         "weight_dtype": str(layer.weight.dtype)})
    return manifest


def lora_modules(model):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, LoRALinear)]


def lora_parameters(model):
    result = []
    for _, module in lora_modules(model):
        result += [module.lora_A, module.lora_B]
    return result


@contextlib.contextmanager
def disabled(model):
    """Bare host for paired comparisons (the optional chunk head stays as it is, like QuIC)."""
    modules = [module for _, module in lora_modules(model)]
    flags = [module.enabled for module in modules]
    try:
        for module in modules:
            module.enabled = False
        yield model
    finally:
        for module, flag in zip(modules, flags):
            module.enabled = flag


def unwrap(model):
    """Replace wrappers by their untouched base layers (used before a verifying reload)."""
    for name, module in lora_modules(model):
        _replace(model, name, module.base_layer)


def merge(model):
    """Replace wrappers by dense layers holding W + scaling * B A (in float32, cast to the host dtype)."""
    for name, module in lora_modules(model):
        _replace(model, name, module.merged_linear())


def _canonical(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_lora(model, directory, host_identity, metadata=None):
    from safetensors.torch import save_file
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"LoRA artifact {directory} already exists")
    modules = lora_modules(model)
    if not modules and getattr(model, "action_head", None) is None:
        raise ValueError("Model has no LoRA layers and no action head")
    settings = {(m.rank, m.alpha) for _, m in modules}
    if len(settings) > 1:
        raise ValueError("Mixed LoRA ranks or alphas are not supported")
    rank, alpha = settings.pop() if settings else (None, None)
    tensors = {}
    for name, module in modules:
        tensors[f"{name}.lora_A"] = module.lora_A.detach().float().cpu().contiguous()
        tensors[f"{name}.lora_B"] = module.lora_B.detach().float().cpu().contiguous()
    if any(not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Nonfinite LoRA tensors")
    binding = _canonical(host_identity)
    directory.mkdir(parents=True)
    save_file(tensors, str(directory / "lora.safetensors"), metadata={"host_identity_sha256": binding})
    payload = {"format": FORMAT, "host_identity": host_identity, "metadata": dict(metadata or {}),
               "lora": ({"rank": rank, "alpha": alpha, "scaling": alpha / rank, "dropout": 0.0, "init": "gaussian",
                         "tensor_dtype": "float32"} if modules else {"head_only": True}),
               "manifest": [{"name": name, "in_features": m.in_features, "out_features": m.out_features}
                            for name, m in modules],
               "tensor_sha256": sha256_file(directory / "lora.safetensors"), "action_head": None}
    head = getattr(model, "action_head", None)
    if head is not None:
        spec = dict(model.config.action_head)
        if host_identity.get("action_head") != spec:
            raise ValueError("Action head configuration must be bound to host identity")
        state = {key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()}
        if any(not torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Nonfinite action head weights")
        save_file(state, str(directory / "action_head.safetensors"), metadata={"host_identity_sha256": binding})
        payload["action_head"] = {"config": spec, "tensor_sha256": sha256_file(directory / "action_head.safetensors")}
    elif host_identity.get("action_head") is not None:
        raise ValueError("Host identity requires a missing action head")
    (directory / "adapter.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    return payload


def is_lora_artifact(directory):
    path = Path(directory) / "adapter.json"
    return path.exists() and json.loads(path.read_text()).get("format") == FORMAT


def load_lora(model, directory, host_identity, *, merge_weights=False):
    """Verify identity and digests, attach the LoRA update (unmerged, or merged into dense weights)."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    directory = Path(directory)
    payload = json.loads((directory / "adapter.json").read_text())
    if payload.get("format") != FORMAT:
        raise ValueError(f"{directory} is not a {FORMAT} artifact")
    if payload.get("host_identity") != host_identity:
        raise ValueError("LoRA host identity does not match the loaded host")
    tensor_file = directory / "lora.safetensors"
    if sha256_file(tensor_file) != payload["tensor_sha256"]:
        raise ValueError("LoRA tensor SHA-256 mismatch")
    binding = _canonical(host_identity)
    with safe_open(str(tensor_file), framework="pt", device="cpu") as saved:
        if (saved.metadata() or {}).get("host_identity_sha256") != binding:
            raise ValueError("LoRA tensors are bound to a different host identity")
    state = load_file(str(tensor_file), device="cpu")
    names = [entry["name"] for entry in payload["manifest"]]
    expected = {f"{n}.{part}" for n in names for part in ("lora_A", "lora_B")}
    if set(state) != expected:
        raise ValueError("LoRA tensor inventory differs from the manifest")
    head_only = payload["lora"].get("head_only", False)
    rank, alpha = (None, None) if head_only else (payload["lora"]["rank"], payload["lora"]["alpha"])
    head_record = payload.get("action_head")
    spec = getattr(model.config, "action_head", None)
    if spec != host_identity.get("action_head") or (head_record is None) != (spec is None):
        raise ValueError("Model, host identity and artifact disagree about the action head")
    if head_only and (names or head_record is None):
        raise ValueError("A head-only artifact has no LoRA targets and requires an action head")
    inject_lora(model, names, rank, alpha, seed=0, allow_empty=head_only)
    with torch.no_grad():
        for name, module in lora_modules(model):
            a, b = state[f"{name}.lora_A"], state[f"{name}.lora_B"]
            if a.shape != module.lora_A.shape or b.shape != module.lora_B.shape or not (
                    torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError(f"LoRA tensor shape or value mismatch for {name}")
            module.lora_A.copy_(a.to(module.lora_A.device))
            module.lora_B.copy_(b.to(module.lora_B.device))
    if head_record is not None:
        if head_record.get("config") != spec:
            raise ValueError("Action head artifact configuration mismatch")
        head_file = directory / "action_head.safetensors"
        if sha256_file(head_file) != head_record["tensor_sha256"]:
            raise ValueError("Action head tensor SHA-256 mismatch")
        model.action_head.load_state_dict(load_file(str(head_file), device="cpu"), strict=True)
    if merge_weights:
        merge(model)
    return payload
