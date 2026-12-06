#!/usr/bin/env bash
# Whole track in one go (main grid, then the BERT loss study); resumable.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
bash scripts/run_xinwei.sh && bash scripts/run_xinwei_transformers.sh
echo "ALL DONE $(date)"
