#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="${1:-${ROOT_DIR}/environment/repo}"
git -C "${REPO_DIR}" apply "${SCRIPT_DIR}/reference.patch"
