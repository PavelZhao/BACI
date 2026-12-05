"""Content identities for loaded backbones and saved decision critics."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import re


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _config(value):
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, Mapping):
        return {key: _config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config(item) for item in value]
    return value


def backbone_identity(backbone, adapter, *, frame_stack=None):
    """Fingerprint the tensors actually restored, without paths, RNG or optimizer state."""
    import jax
    import numpy as np
    from flax.serialization import to_state_dict

    agent = adapter.agent
    networks = {"gfp": ("network",), "fac": ("ac_network", "bc_network")}[backbone]
    h = hashlib.blake2b(digest_size=32, person=b"baci-backbone-v1")

    def add(blob):
        h.update(len(blob).to_bytes(8, "big"))
        h.update(blob)

    def feed(value):
        if isinstance(value, Mapping):
            add(b"mapping")
            add(_json(len(value)))
            for key in sorted(value):
                add(_json(key))
                feed(value[key])
            return
        a = np.asarray(jax.device_get(value))
        if a.dtype.hasobject:
            raise ValueError("Checkpoint parameters contain an unsupported object tensor")
        dtype = a.dtype.newbyteorder("<")
        data = np.ascontiguousarray(a.astype(dtype, copy=False))
        add(b"tensor")
        add(_json([a.shape, dtype.str, dtype.name]))
        add(memoryview(data).cast("B"))

    add(_json([backbone, frame_stack, _config(agent.config)]))
    for name in networks:
        add(name.encode())
        feed(to_state_dict(getattr(agent, name).params))
    return "weights-v1:" + h.hexdigest()


def require_backbone_identity(value):
    if not isinstance(value, str) or not re.fullmatch(r"weights-v1:[0-9a-f]{64}", value):
        raise ValueError("Missing content-based checkpoint identity; path-only records cannot verify model consistency")
    return value


def critic_identity(payload):
    return hashlib.blake2b(payload, digest_size=32, person=b"baci-critic-v1").hexdigest()


def validate_reused_critic(expected, metadata, payload):
    digest = critic_identity(payload)
    if metadata != {**expected, "decision_critic_id": digest}:
        raise ValueError("Saved critic contents, backbone identity or fit settings do not match")
    return digest
