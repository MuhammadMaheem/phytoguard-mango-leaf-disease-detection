#!/usr/bin/env bash
# Rebuild figures, Word report, slides and code zip. Run after editing links.json or re-training.
set -euo pipefail
cd "$(dirname "$0")"
.venv/bin/python scripts/export_embeddings.py
.venv/bin/python scripts/make_figures.py
.venv/bin/python scripts/generate_report.py
.venv/bin/python scripts/generate_slides.py
.venv/bin/python scripts/package_code.py
