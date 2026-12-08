#!/bin/sh
# Main protocol: grid.jsonl (the runs, each 10 s or less on a laptop CPU). Each run's result is checked against grid.jsonl.
set -e
cd "$(dirname "$0")"
[ -f testbed/dataw/val_w4k.npy ] || python3 -I testbed/prepare_data.py
python3 analysis/rerun_grid.py grid.jsonl
