"""Generate all DonorSupport publication figures (Fig. 1-4, Fig. S1-S3, Graphical Abstract) sequentially."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "Fig1_paradox_dissection.py",
    "Fig2_atlas_monopolies.py",
    "Fig3_orthogonality_integration.py",
    "Fig4_lodo_calibration.py",
    "FigS1_targeted_verification.py",
    "FigS2_detectors_sensitivity.py",
    "FigS3_deployment_diagnostics.py",
    "GraphicalAbstract.py",
]


def main() -> None:
    t0 = time.perf_counter()
    for name in SCRIPTS:
        script = FIG_DIR / name
        print(f"=== Running {name} ===", flush=True)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"[FAIL] {name} exited with code {res.returncode}")
    print(f"\n[DONE] Built all {len(SCRIPTS)} DonorSupport figures in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
