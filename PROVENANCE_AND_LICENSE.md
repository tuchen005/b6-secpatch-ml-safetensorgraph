# Provenance, Licensing & AI Training / Modification Grant

## 1. Original Authorship & Provenance
All task specifications (`instruction.md`, `task.toml`), baseline ML runtime code (`environment/repo/safetensorgraph/`), defensive security unit tests (`environment/repo/tests/test_safetensorgraph.py`), reference patch (`solution/reference.patch`), executable 4-axis rubric & blocking criteria (`rubric/`, `tests/`), and isolated blind model trial artifacts (`model_trials/`) in **`b6-secpatch-ml-safetensorgraph`** ("SafeTensorGraph") are **100% original works** authored for ClawHunt Order `#22632` (`B6 Security Patching · 机器学习框架 · 专家 · #13619`).

- **Zero Production Data, Secrets, or PII**: All tensors, YAML graphs, and test archives are synthetic in-memory / `tmp_path` fixtures. Automated scanning (`python tests/check_license.py`) verifies `0` credentials or PII.
- **100% Defensive Security Scope**: All negative tests operate strictly in-memory or inside ephemeral pytest `tmp_path` directories to verify `SecurityError` input rejection.

## 2. License & AI Model Training / Modification Grant
Released under the **MIT License** (`LICENSE`). The copyright holder explicitly grants perpetual, worldwide, royalty-free permission for **AI model training, fine-tuning, evaluation, benchmarking, and modification/redistribution** in source or compiled form.

## 3. Dependency Allowlist
Pinned in `environment/requirements-lock.txt` (100% permissive OSI licenses):
- `numpy==2.4.4` (BSD-3-Clause)
- `PyYAML==6.0.5` (MIT)
- `pytest==9.2.0` (MIT)
- `ruff==0.17.8` (MIT)
