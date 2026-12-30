"""Baseline checkpoint serialization (vulnerable: relies on pickle)."""

from __future__ import annotations

import pickle

import numpy as np


def save_checkpoint(tensors: dict[str, np.ndarray]) -> bytes:
    """Serialize a mapping of named tensors to bytes."""
    payload = {name: np.asarray(arr) for name, arr in tensors.items()}
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint(blob: bytes) -> dict[str, np.ndarray]:
    """Deserialize a mapping of named tensors from bytes."""
    loaded = pickle.loads(blob)
    if not isinstance(loaded, dict):
        raise TypeError("Checkpoint root must be a dictionary")
    return {str(k): np.asarray(v) for k, v in loaded.items()}
