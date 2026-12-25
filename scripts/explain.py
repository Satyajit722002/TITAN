"""Thin convenience CLI delegating to scripts/inference.py explain."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inference import main

if __name__ == "__main__":
    raise SystemExit(main(["explain", *sys.argv[1:]]))
