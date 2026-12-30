"""Offline Python environment verification helper for SafeTensorGraph."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pytest
import yaml


def main() -> int:
    """Verify required Python and package versions."""
    if sys.version_info < (3, 12):
        raise SystemExit(f"Python >= 3.12 required, found {platform.python_version()}")
    print(
        f"ENV OK | Python {platform.python_version()} | "
        f"numpy {np.__version__} | PyYAML {yaml.__version__} | pytest {pytest.__version__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
