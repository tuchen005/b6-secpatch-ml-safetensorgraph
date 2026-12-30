"""Baseline YAML operator-graph config loader (vulnerable: uses unsafe yaml.Loader)."""

from __future__ import annotations

import numpy as np
import yaml

from safetensorgraph.runtime import GraphOp, LinearOp, OperatorGraph, ReluOp, ScaleOp


def load_graph_config(yaml_text: str) -> OperatorGraph:
    """Parse YAML operator-graph configuration into an OperatorGraph."""
    raw = yaml.load(yaml_text, Loader=yaml.Loader)
    if not isinstance(raw, dict) or "ops" not in raw:
        raise ValueError("Config must define an 'ops' list")
    ops: list[GraphOp] = []
    for item in raw["ops"]:
        kind = item["op"]
        if kind == "linear":
            weight = np.asarray(item["weight"], dtype=np.float32)
            bias = np.asarray(item["bias"], dtype=np.float32)
            ops.append(LinearOp(weight=weight, bias=bias))
        elif kind == "relu":
            ops.append(ReluOp())
        elif kind == "scale":
            ops.append(ScaleOp(factor=float(item["factor"])))
        else:
            raise ValueError(f"Unknown operator: {kind}")
    return OperatorGraph(ops=tuple(ops))
