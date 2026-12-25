# Leonardo training scripts (reference)

The trainer that produced the Leonardo (CINECA) QuIC results, among them the H3-Q recipe
(QuIC QP2-N8 on all 423 Linear layers of OpenVLA-7B with an `mlp_chunk` action head,
GPTQ INT4 deployment). The files are byte-identical to the deployed copies
([SHA256SUMS](SHA256SUMS)); keep them unchanged so the run contracts and adapter metadata
of existing runs stay verifiable.

| File | Role |
| --- | --- |
| `train_resumable.py` | Resumable training on top of `quic_petf.tuning` for Slurm time limits |
| `fast_compound.py` | Explicit block-diagonal compound application (`--fast-compound`) |
| `lora_adapter.py` | LoRA reference used for the QuIC vs LoRA comparison |

## What `train_resumable.py` adds to `openvla-quic train`

`train_resumable.py` uses the same algorithm and checks as `openvla-quic train`. It adds:

- **Resumable checkpoints:** atomic checkpoints with the adapter, AdamW state, all RNG states
  and the data-loader position, verified by SHA-256.
  - `SIGUSR1`/`SIGTERM` writes a checkpoint and exits with code 75. Exit code 75 means
    "submit the next segment".
  - Resuming is refused unless the config, data manifest, upstream code, this file and the torch
    version match the checkpoint.
- **LR schedule:** `--lr-schedule cosine`, `--warmup-steps` and `--min-lr-ratio`. The learning rate
  is a pure function of the step, so resuming needs no scheduler state.
- **Separate learning rate for the action head:** `--head-learning-rate`. With `--clip-per-group`
  the adapters and the action head are clipped separately.
- **Reference controls via `--study`:** `peft.method` `head` trains only the action head and
  `lora` trains the LoRA reference.
- **Validation and milestones:**
  - `--validate-every-steps` runs periodic validation on a strided subset.
  - `--export-steps` writes adapter artifacts at milestone steps.
- **Center crop:** `host.center_crop: true` trains with the TF center crop that inference
  applies.
- **Determinism:** `--deterministic --sdpa-math` gives bitwise reproducible training, including
  resume after `scancel` or a crash.

## Compound application

`fast_compound.py` implements `explicit-blockdiag-v1`, the default of
`training.compound_application` in `openvla-quic train`.

- **This library:** `quic-peft-vla` provides `EXPLICIT_BLOCKDIAG`, so `fast_compound.install()` calls
  `set_compound_application("explicit-blockdiag-v1")`. The saved adapter records the
  application.
- **Older libraries (`e727b31`):** `install()` patches `CompoundOperator.forward` with the same
  numerics. Both paths are bitwise identical on every Leonardo layer shape.

## Usage

Run the trainer next to `fast_compound.py` and `lora_adapter.py`. It imports them from its own
directory.

```bash
python scripts/leonardo/train_resumable.py --config CONFIG.json --output RUN/train --state RUN/state \
    --fit-action-normalization --fast-compound --lr-schedule cosine --warmup-steps 500 --min-lr-ratio 0.1
# exit 75: checkpointed, rerun the same command to continue
```

H3-Q used `training.learning_rate` 3e-4, 10 000 steps and seed 7. The recipe, configs and
evaluation are documented in the EuroHPC repository (`handoff/RECIPE_H3Q_GPTQ.md`).
