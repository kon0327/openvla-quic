"""Explicit block-diagonal application of QuIC compound rotations: an opt-in training speed-up.

quic_petf_vla e727b31 applies C2 implicitly at every token position: it scatters the pair coordinates into
an antisymmetric n x n tensor per position, multiplies by the base on both sides and gathers the upper
triangle, in float32. With QuIC on every Linear of OpenVLA-7B (quic-b design B, 423 modules) that path
dominated training: 31.7 s/optimizer step in the 2026-11-20 smoke vs 3.4 s for LoRA r = 32 and 4.2 s for
the C1-only profile. On an RTX 4090 one 4096-output QP2 module took 23.6 ms forward+backward at 2240
positions (library) vs 3.6 ms here; an 11008-output module 42.1 vs 9.4 ms.

install() replaces CompoundOperator.forward. Per call it builds each block's rotation
    R = diag(C1, C2, [C3], I_padding)            in the construction dtype (float32),
with C2(A) = (P A P^T) * (Q A Q^T) - (P A Q^T) * (Q A P^T) from one-hot selectors P, Q of the pair indices
(dense products, no repeated-index scatter in the backward pass), casts R to the activation dtype and
applies it with one batched GEMM. This is the explicit BF16 compound application the library used before
its implicit C2 (quic-peft-vla README). Parameters, the exact identity at initialization, the artifact
format and the adapter API are unchanged; outputs differ from e727b31 by bf16 rounding of the C2 block only
(the library applies C1 in bf16 as well). C3 uses the library's compound_matrix, as the library does.
test_fast_compound.py compares outputs and gradients with the library.

quic-peft-vla (branch explicit-compound-application, after e727b31) ships the same numerics as
set_compound_application("explicit-blockdiag-v1"), bitwise identical to this module on every quic-b shape
(outputs, gradients, cached inference; RTX 4090, torch 2.2). install() uses it when the installed library
provides it and patches CompoundOperator.forward otherwise (the e727b31 image).
"""
import torch
import torch.nn.functional as F

IMPLEMENTATION = "explicit-blockdiag-v1"
_original = None


def _selectors(operator, base):
    cached = getattr(operator, "_fast_compound_selectors", None)
    if (cached is not None and cached[0].device == base.device and cached[0].dtype == base.dtype
            and not cached[0].is_inference()):
        return cached
    n = operator.config.base_size
    # The first call may come from torch.inference_mode() (host validation); tensors created there cannot be
    # saved for a later backward pass, so the cached selectors are always ordinary tensors.
    with torch.inference_mode(False):
        pairs = operator.indices_2.to(base.device)
        cached = (F.one_hot(pairs[:, 0], n).to(base.dtype), F.one_hot(pairs[:, 1], n).to(base.dtype))
    operator._fast_compound_selectors = cached
    return cached


def rotation_blocks(operator):
    """[count, block, block] rotations of one CompoundOperator in its construction dtype."""
    from quic_petf_vla.adapter import _CONSTRUCTION_DTYPES, compound_matrix
    config = operator.config
    count, size = config.block_count, operator.block_size
    base = operator.base(_CONSTRUCTION_DTYPES[config.construction_dtype])
    if config.share_across_blocks:
        base = base.expand(count, -1, -1)
    pieces = []
    for order in config.orders:
        if order == 1:
            pieces.append(base)
        elif order == 2:
            first, second = _selectors(operator, base)
            left_first, left_second = first @ base, second @ base
            pieces.append((left_first @ first.T) * (left_second @ second.T)
                          - (left_first @ second.T) * (left_second @ first.T))
        else:
            pieces.append(compound_matrix(base, order, getattr(operator, "indices_%d" % order, None)))
    if len(pieces) == 1 and not operator.padding_per_block:
        return pieces[0]
    rotation = base.new_zeros(count, size, size)
    start = 0
    for piece in pieces:
        end = start + piece.shape[-1]
        rotation[:, start:end, start:end] = piece
        start = end
    if operator.padding_per_block:
        diagonal = torch.arange(start, size, device=base.device)
        rotation[:, diagonal, diagonal] = 1.0
    return rotation


def _rotation(self, values):
    """Activation-dtype rotation; cached for inference (no grad, eval mode) until the parameter changes.

    Autoregressive decoding calls every adapter once per generated token with a single position, where
    rebuilding 423 rotations dominated latency (1.7 s per action in the 2026-11-20 smoke). The cache key is
    the parameter's version counter (bumped by optimizer steps and copy_ loads), so the cached tensor is
    exactly the one a rebuild would produce. Training (grad enabled) never uses it and drops it.
    """
    parameter = self.base.parameter
    if torch.is_grad_enabled() or self.training:
        self.__dict__.pop("_fast_compound_cache", None)
        with torch.autocast(device_type=values.device.type, enabled=False):
            return rotation_blocks(self).to(dtype=values.dtype)
    key = (parameter._version, parameter.data_ptr(), values.dtype, values.device)
    cached = self.__dict__.get("_fast_compound_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    with torch.autocast(device_type=values.device.type, enabled=False):
        rotation = rotation_blocks(self).to(dtype=values.dtype)
    self.__dict__["_fast_compound_cache"] = (key, rotation)
    return rotation


def forward(self, values):
    if tuple(self.config.orders) == (1,) and not self.padding_per_block:
        return _original(self, values)   # C1-only: the library path is already explicit (bitwise identical)
    if values.shape[-1] != self.out_features:
        raise ValueError(f"expected {self.out_features} output coordinates")
    count, size = self.config.block_count, self.block_size
    rotation = _rotation(self, values)
    # Token/spatial positions are GEMM rows of each block (no per-position matrices).
    rows = values.reshape(-1, count, size).transpose(0, 1)
    rotated = torch.bmm(rows, rotation.transpose(-1, -2))
    return rotated.transpose(0, 1).reshape_as(values)


def _library():
    import quic_petf_vla
    return quic_petf_vla if getattr(quic_petf_vla, "EXPLICIT_BLOCKDIAG", None) == IMPLEMENTATION else None


def install():
    """Idempotently route every CompoundOperator (Linear and Conv2d adapters) through these numerics."""
    global _original
    library = _library()
    if library is not None:
        library.set_compound_application(IMPLEMENTATION)   # same record: the numerics are identical
        return {"compound_application": IMPLEMENTATION}
    from quic_petf_vla import adapter
    if _original is None:
        _original = adapter.CompoundOperator.forward
        adapter.CompoundOperator.forward = forward
    return {"compound_application": IMPLEMENTATION}


def uninstall():
    global _original
    library = _library()
    if library is not None:
        library.set_compound_application(library.IMPLICIT_C2)
        return
    from quic_petf_vla import adapter
    if _original is not None:
        adapter.CompoundOperator.forward = _original
        _original = None
