"""Baseline strided tensor view builder (vulnerable: missing overflow & bounds checks)."""

from __future__ import annotations

import numpy as np


def build_tensor_view(
    raw_bytes: bytes | bytearray | memoryview,
    dtype_name: str,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    byte_offset: int = 0,
    max_bytes: int = 64 * 1024 * 1024,
) -> np.ndarray:
    """Construct a strided NumPy tensor view over raw bytes."""
    _ = max_bytes
    dtype = np.dtype(dtype_name)
    base = np.frombuffer(raw_bytes, dtype=np.uint8, offset=max(0, byte_offset))
    return np.ndarray(shape=shape, dtype=dtype, buffer=base, strides=strides)
