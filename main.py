#!/usr/bin/env python3
"""Hold Shift + mouse side button to record, release to transcribe and paste."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from manuo.cli import main

if __name__ == "__main__":
    main()
