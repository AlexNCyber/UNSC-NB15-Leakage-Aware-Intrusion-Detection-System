#!/usr/bin/env bash
# Full pipeline. Usage: ./run_all.sh <data_dir>   (default: data)
set -euo pipefail
DATA="${1:-data}"
python -W ignore run_experiments.py --data "$DATA" --exp A B C --seeds 3 --out results
python -W ignore tune.py --data "$DATA" --out results
python -W ignore bootstrap.py --cfg tuned
python -W ignore bootstrap.py --cfg default
[ -f run_multiclass.py ] && python -W ignore run_multiclass.py --data "$DATA" --out results
python verify.py "$DATA"
python make_tables.py
python make_figures.py
