"""Executable entrypoint supporting `python src/main.py` and `python -m src.main`."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when executed directly as `python src/main.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
