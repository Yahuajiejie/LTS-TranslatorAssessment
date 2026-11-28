#!/usr/bin/env python3
"""
Step 3 One-Click Evaluation Pipeline Runner (Cross-Platform: Windows / Ubuntu / macOS)
======================================================================================
Executes the complete modular Step 3 pipeline in strict order:
  1. G0/evaluate.py  (chrF++ + BERTScore-F1 + COMET-DA)
  2. G1/evaluate.py  (chrF++ + BERTScore-F1 + COMET-DA)
  3. G2/evaluate.py  (chrF++ + BERTScore-F1 + COMET-DA)
  4. G3/evaluate.py  (chrF++ + BERTScore-F1 + COMET-DA)
  5. G4/evaluate.py  (chrF++ consistency + BERTScore-F1 consistency + CometKiwi QE)
  6. aggregate/aggregate.py        (Cross-group summary, 4-step statistical analysis & figures)
  7. aggregate/build_human_eval.py (Stratified 100-sentence, 3-dimension, 3-rater Excel workbook)

Usage:
  Full run on RTX 5090 (with COMET-DA & CometKiwi QE):
      python experiment/scripts/step3_evaluate/run_all.py

  Dry-run / local run without COMET (e.g. on Mac without unbabel-comet):
      python experiment/scripts/step3_evaluate/run_all.py --skip-comet

  Skip regenerating human_eval_100_3raters.xlsx (to avoid overwriting completed ratings!):
      python experiment/scripts/step3_evaluate/run_all.py --skip-human-workbook
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEP3_DIR = Path(__file__).resolve().parent


def run_step(script_rel: str, extra_args: list[str] | None = None) -> None:
    script_path = STEP3_DIR / script_rel
    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    print(f"\n{'=' * 76}\n>>> Running: {script_rel} {' '.join(extra_args or [])}\n{'=' * 76}")
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        raise SystemExit(f"[FAILED] {script_rel} exited with code {result.returncode} ({elapsed:.1f}s)")
    print(f"[OK] {script_rel} finished in {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click runner for Step 3 Translation Evaluation.")
    parser.add_argument(
        "--skip-comet",
        action="store_true",
        help="Skip COMET-DA (G0-G3) and CometKiwi QE (G4) scoring.",
    )
    parser.add_argument(
        "--skip-human-workbook",
        action="store_true",
        help="Skip regenerating human_eval_100_3raters.xlsx (recommended once raters start scoring).",
    )
    parser.add_argument(
        "--only-aggregate",
        action="store_true",
        help="Skip G0-G4 scoring and run aggregate + statistical analysis only.",
    )
    args = parser.parse_args()

    t_start = time.time()
    group_args = ["--skip-comet"] if args.skip_comet else []

    if not args.only_aggregate:
        for g in ("G0", "G1", "G2", "G3", "G4"):
            run_step(f"{g}/evaluate.py", group_args)

    run_step("aggregate/aggregate.py")

    if not args.skip_human_workbook:
        run_step("aggregate/build_human_eval.py")

    print(f"\n{'=' * 76}")
    print(f"ALL STEP 3 TASKS COMPLETED SUCCESSFULLY in {time.time() - t_start:.1f}s!")
    print(f"{'=' * 76}")


if __name__ == "__main__":
    main()
