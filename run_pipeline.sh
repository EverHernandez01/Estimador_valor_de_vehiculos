#!/usr/bin/env bash
# Full Fasecolda pipeline: reports, preprocessing, training and evaluation.
set -euo pipefail
cd "$(dirname "$0")"

python scripts/01_data_report.py
python scripts/02_preprocess.py
python src/train.py
python src/evaluate.py
