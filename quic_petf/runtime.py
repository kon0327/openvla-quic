"""Checkpoint and adapter composition for direct Python use, CLI, and serving."""

import copy
import json
from pathlib import Path


# OpenVLA cca67fa with QuIC e727b31, used by Leonardo's fast_compound bridge.
_LEONARDO_SOURCE = {
    "integration_source_sha256": "e5f4a25892fece69b9d4893ec43e3a97562fc67ca39bdf82e002935daeacd0d8",
    "quic_method_sha256": "d49cb419a20a44acee170e62313c67b3f4dcc477cb70cb552016a61e5c1afdf3",
}


# OpenVLA 8ee913f with QuIC 7aa4904: the same artifacts and numerics; this source only scoped the adapter's
# compound application to loading and predict(), so direct model calls ran in the process default.
_SCOPED_APPLICATION_SOURCE = {
    "integration_source_sha256": "a1912b393cae6e5b689949c831a4529bfceb0bef53a9c5acff78d1d3eb602cd3",
}
_COMPATIBLE_SOURCES = (_LEONARDO_SOURCE, _SCOPED_APPLICATION_SOURCE)


def bound_adapter_host_identity(saved, actual):
    """Verify the current host and return the identity used to bind artifact bytes."""
    if saved != actual and all(saved != {**actual, **source} for source in _COMPATIBLE_SOURCES):
        raise ValueError("Adapter host identity mismatch for checkpoint, method, source, or normalization")
    return saved


_BOUND_OPERATOR = None


def bind_compound_application(model, application):
    """Run every QuIC adapter of ``model`` in ``application``, whatever the caller's context.

    The application is a property of the trained adapter. Bound to its operators it also holds for direct
    ``model(...)`` and submodule calls, HF ``generate``, merged weights and gradient-checkpoint recomputation
    in other threads, where a context-scoped selection is not visible. Returns the number of bound operators.
    """
    global _BOUND_OPERATOR
    from quic_petf_vla import COMPOUND_APPLICATIONS, CompoundOperator, use_compound_application
    if application not in COMPOUND_APPLICATIONS:
        raise ValueError(f"compound application must be one of {COMPOUND_APPLICATIONS}")
    if _BOUND_OPERATOR is None:
        class BoundCompoundOperator(CompoundOperator):
            """A CompoundOperator that always applies its rotations with ``bound_compound_application``."""

            def forward(self, values):
                with use_compound_application(self.bound_compound_application):
                    return super().forward(values)

        BoundCompoundOperator.__module__, BoundCompoundOperator.__qualname__ = __name__, "_BoundCompoundOperator"
        globals()["_BoundCompoundOperator"] = _BOUND_OPERATOR = BoundCompoundOperator
    count = 0
    for module in model.modules():
        if isinstance(module, CompoundOperator):
            if type(module) is CompoundOperator:
                module.__class__ = _BOUND_OPERATOR
            module.bound_compound_application = application
            count += 1
    return count


def adapter_host(host, adapter_path):
    """Restore the saved preprocessing/normalization contract before host loading."""
    host = copy.deepcopy(host)
    payload = json.loads((Path(adapter_path) / "adapter.json").read_text())
    saved = payload["host_identity"]
    host.setdefault("checkpoint_id", saved["checkpoint_id"])
    if "action_head" in host and host["action_head"] != saved.get("action_head"):
        raise ValueError("Requested model action head differs from artifact")
    if saved.get("action_head") is not None:
        host["action_head"] = saved["action_head"]
    metadata = payload.get("metadata", {})
    preprocessing = metadata.get("preprocessing", {})
    for key in ("prompt_style", "center_crop"):
        if key in preprocessing:
            if key in host and host[key] != preprocessing[key]:
                raise ValueError(f"Adapter preprocessing mismatch: {key}")
            host[key] = preprocessing[key]
    normalization = metadata.get("normalization_contract", {})
    key = normalization.get("unnorm_key")
    if key:
        if host.get("unnorm_key", key) != key:
            raise ValueError("Adapter and host unnorm_key differ")
        host["unnorm_key"] = key
    if normalization.get("mode") == "train-q99":
        host["action_normalization"] = {key: {"action": normalization["action_statistics"]}}
        host["normalization_contract_sha256"] = normalization["sha256"]
    return host, payload


def adapter_compound_application(payload):
    """Compound application an adapter artifact was trained with.

    The library record (``compound_application``) wins. Artifacts trained before
    it existed with the external fast_compound.py bridge carry the same name in
    ``metadata.implementation.compound_application``; anything else used the
    library default ``implicit-c2``.
    """
    from quic_petf_vla import COMPOUND_APPLICATIONS, IMPLICIT_C2
    name = payload.get("compound_application")
    if name is None:
        name = (payload.get("metadata", {}).get("implementation") or {}).get("compound_application")
    name = name or IMPLICIT_C2
    if name not in COMPOUND_APPLICATIONS:
        raise ValueError(f"Adapter needs unknown compound application {name!r}")
    return name


def require_center_crop_runtime(host):
    """Fail at load time, not at the first action, when the TF center crop cannot run."""
    import importlib.util
    if host.get("center_crop", False) and importlib.util.find_spec("tensorflow") is None:
        raise ImportError("center_crop uses the TensorFlow crop of the finetuned OpenVLA hosts; "
                          "install the 'rlds' extra (or tensorflow-cpu==2.15.0 next to 'serve')")


def load_policy(host, adapter_path=None, *, baseline=False):
    """Load a local dense checkpoint and optional QuIC artifact without OVLAB.

    Returns a policy with ``predict(rgb_uint8, instruction)``. The underlying
    model remains available as ``policy.model`` with normal HF APIs.
    Each loaded policy uses the compound application recorded by its adapter,
    bound to its QuIC operators, so direct ``policy.model`` calls use it too.
    """
    from .host import OpenVLAQuICPolicy, checkpoint_identity, load_host
    host = copy.deepcopy(host)
    payload = None
    if adapter_path is not None:
        host, payload = adapter_host(host, adapter_path)
    identity = checkpoint_identity(host)
    require_center_crop_runtime(host)
    from quic_petf_vla import compound_application, use_compound_application
    application = compound_application()
    if payload is not None:
        identity = bound_adapter_host_identity(payload["host_identity"], identity)
        application = adapter_compound_application(payload)
    model, processor, runtime = load_host(host)
    if adapter_path is not None:
        with use_compound_application(application):
            model.load_quic_adapter(adapter_path, identity)
        bind_compound_application(model, application)
        contract = payload.get("metadata", {}).get("normalization_contract", {})
        if contract.get("action_statistics") != model.norm_stats[host["unnorm_key"]]["action"]:
            raise ValueError("Loaded normalization differs from the adapter contract")
    policy = OpenVLAQuICPolicy(model, processor, host, baseline=baseline, compound_application=application)
    runtime["compound_application"] = application
    policy.host_identity, policy.runtime = identity, runtime
    return policy
