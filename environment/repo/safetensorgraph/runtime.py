"""Locked runtime primitives and operator graph execution for SafeTensorGraph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class SecurityError(ValueError):
    """Raised whenever untrusted ML assets fail security validation."""


@dataclass(frozen=True)
class LinearOp:
    """Affine projection y = x @ weight.T + bias."""

    weight: np.ndarray
    bias: np.ndarray

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply linear transformation along the last axis."""
        return np.asarray(x, dtype=np.float32) @ self.weight.T + self.bias


@dataclass(frozen=True)
class ReluOp:
    """Element-wise rectified linear unit."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply ReLU activation."""
        return np.maximum(np.asarray(x, dtype=np.float32), np.float32(0.0))


@dataclass(frozen=True)
class ScaleOp:
    """Scalar multiplication operator."""

    factor: float

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Scale input tensor by constant factor."""
        return np.asarray(x, dtype=np.float32) * np.float32(self.factor)


GraphOp = LinearOp | ReluOp | ScaleOp


@dataclass(frozen=True)
class OperatorGraph:
    """Sequential operator graph over float32 feature batches."""

    ops: tuple[GraphOp, ...]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Execute all operators sequentially."""
        out = np.asarray(x, dtype=np.float32)
        for op in self.ops:
            out = op.forward(out)
        return out
