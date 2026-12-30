# SafeTensorGraph — 4-Axis Executable Rubric & Blocking Criteria

All **16 binary checks** (4 per axis) and **4 blocking criteria (`BLK-01..04`)** are evaluated automatically by `python tests/grade_rubric.py`.

## Axes
- **Code Quality (`CQ-01..04`)**: Zero unsafe deserialization/eval primitives in AST, full public type annotations, `max_cc <= 10`, explicit `yaml.safe_load` & `STG1` binary validation.
- **Test Quality (`TQ-01..04`)**: `12/12` benign parity PASS, `8/8` defensive security tests PASS, `20/20` pytest PASS, `2/2` adversarial mutants rejected.
- **Modification Scope (`MS-01..04`)**: Only the 4 allowed `safetensorgraph/` files edited; `runtime.py`, `__init__.py`, and `tests/test_safetensorgraph.py` SHA-256 immutable; stdlib + `numpy` + `yaml` only.
- **Code Style (`CS-01..04`)**: `ruff` 0 warnings, module docstrings present, pure LF UTF-8 parsing, clean `git apply --check`.
