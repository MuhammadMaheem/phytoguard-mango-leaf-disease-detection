"""Zip the source you upload as the "code link" (no data, models, backups or personal links file)."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["src", "app", "scripts", "tests", "README.md", "requirements.txt", "run_dashboard.sh", "make_docs.sh",
           "Plant_Disease_ML_Pipeline.ipynb"]
OUT = ROOT / "Assignment3_code.zip"
EXCLUDE = {"make_study_guide.py"}  # personal study aid, not part of the submission


def main() -> None:
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in INCLUDE:
            path = ROOT / entry
            files = [path] if path.is_file() else sorted(path.rglob("*"))
            for file in files:
                if file.is_file() and "__pycache__" not in file.parts and file.name not in EXCLUDE:
                    archive.write(file, file.relative_to(ROOT))
    print(f"Wrote {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
