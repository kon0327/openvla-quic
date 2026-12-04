"""Checkpoint and adapter composition for direct Python use, CLI, and serving."""

import copy
import json
from pathlib import Path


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
    With an adapter, the process-wide compound application is set to the one
    the adapter was trained with (``runtime["compound_application"]``); one
    process therefore serves adapters of a single application.
    """
    from .host import OpenVLAQuICPolicy, checkpoint_identity, load_host
    host = copy.deepcopy(host)
    payload = None
    if adapter_path is not None:
        host, payload = adapter_host(host, adapter_path)
    identity = checkpoint_identity(host)
    if payload is not None and identity != payload["host_identity"]:
        raise ValueError("Adapter host identity does not match checkpoint, method, source, or normalization")
    require_center_crop_runtime(host)
    application = None
    if payload is not None:
        from quic_petf_vla import set_compound_application
        application = adapter_compound_application(payload)
    model, processor, runtime = load_host(host)
    if adapter_path is not None:
        set_compound_application(application)
        model.load_quic_adapter(adapter_path, identity)
        contract = payload.get("metadata", {}).get("normalization_contract", {})
        if contract.get("action_statistics") != model.norm_stats[host["unnorm_key"]]["action"]:
            raise ValueError("Loaded normalization differs from the adapter contract")
    policy = OpenVLAQuICPolicy(model, processor, host, baseline=baseline)
    from quic_petf_vla import compound_application
    runtime["compound_application"] = compound_application()
    policy.host_identity, policy.runtime = identity, runtime
    return policy
