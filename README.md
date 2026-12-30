# SafeTensorGraph — B6 Security Patching · 机器学习框架 · 专家（`#13619` / Order `#22632`）

**SafeTensorGraph** is a 100% original, Harbor-structured **B6 Expert Security Patching** benchmark targeting four coupled vulnerabilities in a Python/NumPy ML checkpoint and operator-graph runtime:

1. **Untrusted Checkpoint Deserialization (`checkpoint.py`)**: Replace `pickle.loads` with a strict pure-data `STG1` binary manifest + raw little-endian tensor format rejecting pickled payloads with `SecurityError`.
2. **Strided Tensor View Overflow & OOB Bounds (`tensor_view.py`)**: Enforce dtype allowlist, non-negative dimensions/strides/offsets, arbitrary-precision byte-count caps, and full min/max byte-span bounds returning read-only views.
3. **Weight Archive ZipSlip, Symlink & Decompression-Bomb Escape (`archive.py`)**: Pre-validate paths, reject `..`/absolute/drive-prefixed/symlink entries, enforce `resolve().is_relative_to(dest)`, and bound streamed decompressed bytes.
4. **Unsafe YAML Operator-Graph Loading (`config_loader.py`)**: Replace `yaml.load(..., Loader=yaml.Loader)` with `yaml.safe_load` plus strict operator-graph schema and finite-number validation.

## Quickstart & Automated Verification (100% Offline, Python 3.12+)
```bash
python environment/setup_venv.py
python tests/check_package.py
python tests/grade_rubric.py --target=baseline --expect-fail
python tests/grade_rubric.py --target=solution --output=verification_report.json
python tests/verify_trial_artifact.py
python tests/check_license.py
```
