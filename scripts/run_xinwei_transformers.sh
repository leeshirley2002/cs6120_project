#!/usr/bin/env bash
# Loss study on the pre-trained family: BERT-base fine-tuned with CE / class weights / focal (gamma 2)
# on BGL C. On a 4-core CPU one run takes ~35 min (M7 messages reach 64 word pieces), so only C is
# run here; on a GPU add --splits "T_s*" and --losses cwsqrt focal1 for the full grid.
set -euo pipefail
python -m triage.finetune --corpus bgl --splits C --encoders bert --losses ce cw focal2 --skip-done
python -m triage.dense_report
