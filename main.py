from __future__ import annotations

import argparse
import subprocess
import sys

from predict import generate_predictions
from src.charts import generate_report_figures
from src.config import OUTPUT_DECEMBER_FILE, PROJECT_ROOT, ROOT_PREDICTIONS_FILE
from train import train_and_select


def run_scorer() -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "score.py"),
        "--predictions",
        str(ROOT_PREDICTIONS_FILE),
        "--december-predictions",
        str(OUTPUT_DECEMBER_FILE),
    ]
    print("\nRunning official score.py validation...")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Spotter freight rate prediction pipeline.")
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip multi-model CV & tuning and fit the selected final model directly.",
    )
    args = parser.parse_args()

    train_and_select(skip_cv=args.skip_cv)
    generate_predictions()
    run_scorer()
    generate_report_figures()
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
