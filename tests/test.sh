#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"
python tests/check_package.py
python tests/grade_rubric.py --target=baseline --expect-fail
python tests/grade_rubric.py --target=solution --output=verification_report.json
python tests/verify_trial_artifact.py
python tests/check_license.py
