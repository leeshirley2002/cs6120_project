#!/usr/bin/env bash
# Xinwei's track: every run behind the dense-model, imbalance and error-analysis results.
# Run from the repo root after the shared build (data/processed + data/splits). CPU only;
# about 10 h on a 4-core laptop. Every step appends to results/results_dense.csv and skips
# runs already there (--skip-done), so the script can be restarted after an interruption.
set -euo pipefail
SPLITS_BGL=(C T_s0 T_s1 T_s2 T_s3 T_s4)
LOSSES=(cw cwsqrt focal1 focal2)

# 1. TextCNN representations on BGL (M7, cross-entropy): Word2Vec / FastText, fine-tuned / frozen, random init
python -m triage.textcnn --corpus bgl --splits "${SPLITS_BGL[@]}" --embs w2v ft rand --modes finetune frozen \
    --losses ce --skip-done

# 2. Imbalance losses on BGL: TextCNN (FastText, fine-tuned) and softmax regression on TF-IDF
python -m triage.textcnn --corpus bgl --splits "${SPLITS_BGL[@]}" --embs ft --modes finetune \
    --losses "${LOSSES[@]}" --skip-done
python -m triage.softmax_tfidf --corpus bgl --splits "${SPLITS_BGL[@]}" --feats word \
    --losses ce "${LOSSES[@]}" --skip-done
python -m triage.softmax_tfidf --corpus bgl --splits C --feats char --losses ce "${LOSSES[@]}" --skip-done
# class-weighted word baselines on C (the shared results.csv has them only for T)
grep -q '^[^,]*,[^,]*,bgl,alert,C,.*,word-svm+cw,' results/results_dense.csv 2>/dev/null || \
    python -m triage.baselines --corpus bgl --splits C --views m7 --feats word --cw-only --results results/results_dense.csv

# 3. Support tickets (random splits only): linear baselines, TextCNN, losses
grep -q '^[^,]*,[^,]*,tickets,.*,word-svm,' results/results_dense.csv 2>/dev/null || \
    python -m triage.baselines --corpus tickets --splits R_s0 R_s1 R_s2 --views m7 --cw --results results/results_dense.csv
python -m triage.textcnn --corpus tickets --splits R_s0 R_s1 R_s2 --embs w2v ft rand --modes finetune frozen \
    --losses ce --skip-done
python -m triage.textcnn --corpus tickets --splits R_s0 R_s1 R_s2 --embs ft --modes finetune \
    --losses "${LOSSES[@]}" --skip-done
python -m triage.softmax_tfidf --corpus tickets --splits R_s0 R_s1 R_s2 --feats word \
    --losses ce "${LOSSES[@]}" --skip-done

# 4. Raw view on BGL C: does FastText's subword composition help with unseen identifiers?
# (frozen only: the raw vocabulary has ~0.5M tokens, so fine-tuning the embedding table takes
#  1-2 h per run on a CPU; the frozen runs isolate the Word2Vec <unk> vs FastText subword effect)
python -m triage.textcnn --corpus bgl --splits C --views raw --embs w2v ft --modes frozen \
    --losses ce --skip-done

# 5. Training-seed variance on BGL C (C has a single split)
python -m triage.textcnn --corpus bgl --splits C --embs w2v ft rand --modes finetune frozen --losses ce \
    --seeds 1 2 --skip-done
python -m triage.textcnn --corpus bgl --splits C --embs ft --modes finetune --losses "${LOSSES[@]}" \
    --seeds 1 2 --skip-done

# 6. Sanity-check corpora under C
python -m triage.textcnn --corpus openstack --splits C --embs w2v ft --modes finetune --losses ce --skip-done
python -m triage.textcnn --corpus hdfs --splits C --embs w2v ft --modes finetune --losses ce --skip-done
python -m triage.textcnn --corpus hdfs_sessions --splits C --embs w2v ft --modes finetune --losses ce --skip-done

# 7. Error analysis of unseen templates and summary tables
python -m triage.error_analysis --corpus bgl --split C
python -m triage.dense_report
