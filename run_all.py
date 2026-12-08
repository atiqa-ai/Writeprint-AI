"""Build real 5000-row combined corpus if needed, then train and evaluate."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
CSV = BASE / "output" / "writeprint_combined_5000.csv"


def run(script: Path) -> None:
    print("RUNNING", script.relative_to(BASE), flush=True)
    subprocess.run([sys.executable, str(script)], cwd=BASE, check=True)


if __name__ == "__main__":
    if not CSV.exists():
        run(BASE / "scripts" / "build_combined_dataset.py")
    run(BASE / "repair_dataset_duplicates.py")
    run(BASE / "train_models.py")
