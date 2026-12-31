"""Unified reproduction entry point for DonorSupport benchmarks, macros, figures, and tests."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent


def _run(rel_script: str, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(REPO_ROOT / rel_script)] + (extra or [])
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce DonorSupport results, macros, and figures.")
    parser.add_argument(
        "--mode",
        choices=["all", "benchmarks", "macros", "figures", "tests"],
        default="all",
    )
    args = parser.parse_args()

    if args.mode in ("all", "benchmarks"):
        _run("benchmarks/suite_paradox_dissection.py")
        _run("benchmarks/suite_monopoly_audit.py")
        _run("benchmarks/suite_orthogonality_integration.py")
        _run("benchmarks/suite_lodo_calibration.py")
        _run("benchmarks/suite_scvi_check.py")
        _run("benchmarks/suite_targeted_verification.py")
        _run("benchmarks/suite_final_polish_checks.py")
        _run("benchmarks/build_viz_caches.py")
    if args.mode in ("all", "benchmarks", "macros"):
        _run("benchmarks/reporting.py")
    if args.mode in ("all", "figures"):
        _run("figures/build_all_figures.py")
    if args.mode in ("all", "tests"):
        _run("tests/test_donorsupport.py", ["--unit"])
        _run("tests/quickstart_anndata.py", ["--synthetic"])


if __name__ == "__main__":
    main()
