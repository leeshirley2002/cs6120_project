#!/usr/bin/env bash
# Loss study on the pre-trained family: BERT-base fine-tuned with all five losses on BGL C.
# Needs one GPU (a V100 run takes 3-6 min; on a 4-core CPU an epoch alone takes ~25 min).
# Early stopping on validation line-level macro-F1 (patience 4), at most 15 epochs; the 30-class
# alert task was still improving at epoch 15, so it gets at most 40.
# --no-cost: latency/memory are measured on CPU like every other model, not on the GPU.
# Takes the highest-numbered GPU with no process on it, so it never shares a busy card.
set -euo pipefail
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
GPU=""
while IFS=, read -r idx uuid mem; do
  uuid=$(echo $uuid); mem=$(echo $mem | cut -d' ' -f1)
  if ! grep -q "$uuid" <<<"$busy" && [ "$mem" -lt 50 ]; then GPU=$idx; fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader)
[ -n "$GPU" ] || { echo "no idle GPU, not starting"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m triage.finetune --corpus bgl --splits C --tasks component severity --encoders bert \
    --losses ce cw cwsqrt focal1 focal2 --epochs 15 --patience 4 --no-cost --skip-done
python -m triage.finetune --corpus bgl --splits C --tasks alert --encoders bert \
    --losses ce cw cwsqrt focal1 focal2 --epochs 40 --patience 4 --no-cost --skip-done
python -m triage.dense_report
