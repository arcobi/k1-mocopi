#!/usr/bin/env python3
"""Retarget the complete restored LAFAN1 corpus to Booster K1."""

import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from k1_motion.gmr_lafan_batch import main

if __name__ == "__main__":
    raise SystemExit(main())
