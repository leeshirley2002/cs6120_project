# Dense models and class imbalance: summary

Reads results/results_dense.csv (this track) and results/results.csv (shared linear
baselines). Macro-F1 in %, subset "all", line level unless stated; T = mean ± sd over T_s0-4;
tickets = mean ± sd over R_s0-2; BGL C TextCNN rows are train seed 0 unless "(3 seeds)".

## 1. BGL: TextCNN vs linear baselines (M7, cross-entropy)

| | component C | component T | severity C | severity T | alert C | alert T |
|---|---|---|---|---|---|---|
| Word SVM (baseline) | 91.8 | 78.2 ± 8.7 | 76.4 | 74.2 ± 22.7 | 59.5 | 68.8 ± 16.4 |
| Char SVM (baseline) | 91.5 | 80.1 ± 12.6 | 81.1 | 65.7 ± 26.2 | 54.8 | 68.8 ± 16.2 |
| TextCNN, random init | 87.6 | 85.5 ± 9.7 | 72.5 | 70.6 ± 23.1 | 58.5 | 29.5 ± 19.2 |
| TextCNN, Word2Vec frozen | 81.3 | 74.1 ± 15.8 | 68.6 | 69.9 ± 20.1 | 55.4 | 28.3 ± 12.0 |
| TextCNN, Word2Vec fine-tuned | 84.5 | 79.1 ± 12.1 | 79.2 | 74.5 ± 23.8 | 54.4 | 56.3 ± 16.2 |
| TextCNN, FastText frozen | 91.2 | 69.3 ± 14.3 | 76.8 | 69.8 ± 22.8 | 55.9 | 17.6 ± 3.9 |
| TextCNN, FastText fine-tuned | 90.7 | 84.5 ± 10.0 | 81.9 | 70.9 ± 17.0 | 52.3 | 37.5 ± 26.7 |

Type level (each unique test message once):

| | component C | component T | severity C | severity T | alert C | alert T |
|---|---|---|---|---|---|---|
| Word SVM (baseline) | 91.4 | 83.8 ± 8.7 | 89.2 | 78.8 ± 13.9 | 59.0 | 68.8 ± 16.3 |
| Char SVM (baseline) | 90.9 | 81.4 ± 12.2 | 83.6 | 73.7 ± 16.4 | 56.6 | 68.8 ± 16.3 |
| TextCNN, random init | 86.1 | 84.6 ± 9.7 | 84.6 | 70.3 ± 15.4 | 58.3 | 29.2 ± 18.4 |
| TextCNN, Word2Vec frozen | 82.6 | 72.4 ± 18.8 | 73.4 | 69.4 ± 11.0 | 53.0 | 28.7 ± 12.2 |
| TextCNN, Word2Vec fine-tuned | 85.4 | 76.3 ± 13.2 | 76.6 | 73.8 ± 13.9 | 52.3 | 59.2 ± 18.2 |
| TextCNN, FastText frozen | 91.6 | 67.1 ± 18.0 | 79.4 | 69.9 ± 20.6 | 54.7 | 18.0 ± 4.2 |
| TextCNN, FastText fine-tuned | 91.6 | 83.5 ± 9.0 | 79.3 | 68.5 ± 21.0 | 51.1 | 37.3 ± 26.7 |

BGL C over train seeds 0-2 (mean ± sd):

| | component C | severity C | alert C |
|---|---|---|---|
| TextCNN, random init | 87.4 ± 0.2 | 70.1 ± 2.5 | 56.3 ± 2.1 |
| TextCNN, Word2Vec frozen | 83.0 ± 3.1 | 71.9 ± 5.0 | 55.5 ± 0.2 |
| TextCNN, Word2Vec fine-tuned | 84.4 ± 0.3 | 78.6 ± 4.2 | 56.4 ± 2.6 |
| TextCNN, FastText frozen | 88.1 ± 4.5 | 80.5 ± 3.2 | 54.4 ± 2.2 |
| TextCNN, FastText fine-tuned | 90.0 ± 0.8 | 81.7 ± 3.6 | 57.1 ± 4.1 |

## 2. BGL C by subset (line-level macro-F1)

| | severity seen_msg | alert seen_msg | severity unseen_msg | alert unseen_msg | severity unseen_tmpl | alert unseen_tmpl |
|---|---|---|---|---|---|---|
| Word SVM (baseline) | 100.0 | 100.0 | 55.3 | 39.8 | 45.0 | 33.0 |
| Char SVM (baseline) | 100.0 | 100.0 | 53.2 | 33.4 | 60.5 | 24.5 |
| TextCNN, random init | 100.0 | 100.0 | 50.7 | 38.4 | 39.0 | 31.2 |
| TextCNN, Word2Vec frozen | 100.0 | 100.0 | 45.6 | 34.2 | 36.4 | 33.0 |
| TextCNN, Word2Vec fine-tuned | 100.0 | 100.0 | 59.3 | 32.9 | 49.9 | 31.2 |
| TextCNN, FastText frozen | 100.0 | 100.0 | 55.2 | 35.0 | 48.7 | 33.3 |
| TextCNN, FastText fine-tuned | 100.0 | 100.0 | 62.2 | 30.0 | 52.9 | 26.6 |

## 3. BGL C: M7 vs raw view

| | component m7 | component raw | severity m7 | severity raw | alert m7 | alert raw |
|---|---|---|---|---|---|---|
| Word SVM (baseline) | 91.8 | 89.7 | 76.4 | 69.3 | 59.5 | 55.9 |
| Char SVM (baseline) | 91.5 | 89.3 | 81.1 | 78.6 | 54.8 | 58.0 |
| TextCNN, random init | 87.6 | – | 72.5 | – | 58.5 | – |
| TextCNN, Word2Vec frozen | 81.3 | 63.2 | 68.6 | 67.0 | 55.4 | 38.7 |
| TextCNN, Word2Vec fine-tuned | 84.5 | – | 79.2 | – | 54.4 | – |
| TextCNN, FastText frozen | 91.2 | 70.1 | 76.8 | 71.9 | 55.9 | 36.8 |
| TextCNN, FastText fine-tuned | 90.7 | – | 81.9 | – | 52.3 | – |

Test-token OOV rate w.r.t. the training split: m7: 3.4%, raw: 31.8%

## 4. BGL: class-imbalance losses

| | component C | component T | severity C | severity T | alert C | alert T |
|---|---|---|---|---|---|---|
| Word SVM (baseline) | 91.8 | 78.2 ± 8.7 | 76.4 | 74.2 ± 22.7 | 59.5 | 68.8 ± 16.4 |
| Word SVM (baseline) + class weights | 90.6 | 83.8 ± 10.4 | 67.9 | 70.5 ± 19.0 | 58.3 | 65.4 ± 15.1 |
| Word softmax regression | 80.8 | 67.9 ± 21.2 | 52.4 | 71.1 ± 18.9 | 48.0 | 26.1 ± 13.3 |
| Word softmax regression + class weights | 74.5 | 75.5 ± 15.2 | 52.4 | 70.9 ± 14.5 | 52.6 | 60.7 ± 18.5 |
| Word softmax regression + sqrt class weights | 88.1 | 77.6 ± 11.0 | 62.0 | 71.9 ± 17.4 | 59.4 | 59.1 ± 13.8 |
| Word softmax regression + focal γ=1 | 83.4 | 77.2 ± 15.2 | 67.0 | 71.0 ± 19.1 | 48.0 | 26.1 ± 13.3 |
| Word softmax regression + focal γ=2 | 88.5 | 73.9 ± 18.7 | 70.3 | 72.8 ± 18.8 | 48.0 | 26.1 ± 13.3 |
| TextCNN, FastText fine-tuned | 90.7 | 84.5 ± 10.0 | 81.9 | 70.9 ± 17.0 | 52.3 | 37.5 ± 26.7 |
| TextCNN, FastText fine-tuned + class weights | 80.3 | 76.5 ± 20.0 | 71.6 | 66.6 ± 12.0 | 30.5 | 49.9 ± 29.7 |
| TextCNN, FastText fine-tuned + sqrt class weights | 89.5 | 84.1 ± 10.8 | 85.7 | 76.3 ± 19.4 | 53.0 | 54.3 ± 15.9 |
| TextCNN, FastText fine-tuned + focal γ=1 | 91.2 | 80.5 ± 11.2 | 80.6 | 73.5 ± 25.5 | 55.9 | 44.2 ± 22.0 |
| TextCNN, FastText fine-tuned + focal γ=2 | 91.2 | 67.3 ± 22.0 | 84.0 | 70.6 ± 23.2 | 59.4 | 54.1 ± 18.9 |
| BERT-base | 68.3 | – | 78.7 | – | 51.9 | – |
| BERT-base + class weights | 90.5 | – | 86.8 | – | 51.7 | – |
| BERT-base + sqrt class weights | 78.1 | – | 86.9 | – | 51.8 | – |
| BERT-base + focal γ=1 | 78.1 | – | 83.0 | – | 52.9 | – |
| BERT-base + focal γ=2 | 89.5 | – | 84.2 | – | 53.0 | – |

BGL C alert type, known classes only (novel classes cannot be helped by any loss):

| | alert C |
|---|---|
| Word SVM (baseline) | 92.7 |
| Word SVM (baseline) + class weights | 92.7 |
| Word softmax regression | 74.9 |
| Word softmax regression + class weights | 83.8 |
| Word softmax regression + sqrt class weights | 92.7 |
| Word softmax regression + focal γ=1 | 74.9 |
| Word softmax regression + focal γ=2 | 74.9 |
| TextCNN, FastText fine-tuned | 81.6 |
| TextCNN, FastText fine-tuned + class weights | 49.2 |
| TextCNN, FastText fine-tuned + sqrt class weights | 85.4 |
| TextCNN, FastText fine-tuned + focal γ=1 | 87.2 |
| TextCNN, FastText fine-tuned + focal γ=2 | 92.7 |
| BERT-base | 86.6 |
| BERT-base + class weights | 81.6 |
| BERT-base + sqrt class weights | 81.0 |
| BERT-base + focal γ=1 | 82.7 |
| BERT-base + focal γ=2 | 82.7 |

Recall (%) of rare / shifted classes, BGL C:

| | component MONITOR | severity FAILURE | severity SEVERE | component HARDWARE |
|---|---|---|---|---|
| Word softmax regression + CE | 0.0 | 1.1 | 1.8 | 99.7 |
| Word softmax regression + class weights | 4.6 | 4.8 | 98.6 | 98.5 |
| Word softmax regression + sqrt class weights | 8.9 | 16.4 | 98.6 | 99.7 |
| Word softmax regression + focal γ=1 | 0.0 | 1.1 | 98.6 | 99.7 |
| Word softmax regression + focal γ=2 | 8.9 | 4.8 | 98.6 | 99.7 |
| TextCNN, FastText fine-tuned + CE | 16.7 | 16.9 | 98.6 | 99.7 |
| TextCNN, FastText fine-tuned + class weights | 20.4 | 16.9 | 98.6 | 99.7 |
| TextCNN, FastText fine-tuned + sqrt class weights | 16.7 | 16.9 | 98.6 | 99.7 |
| TextCNN, FastText fine-tuned + focal γ=1 | 16.7 | 1.2 | 98.6 | 99.7 |
| TextCNN, FastText fine-tuned + focal γ=2 | 16.7 | 12.8 | 98.6 | 99.7 |
| BERT-base + CE | 0.1 | 4.8 | 98.6 | 99.7 |
| BERT-base + class weights | 16.0 | 16.4 | 98.6 | 99.7 |
| BERT-base + sqrt class weights | 4.7 | 16.4 | 98.6 | 99.7 |
| BERT-base + focal γ=1 | 4.6 | 4.8 | 98.6 | 99.7 |
| BERT-base + focal γ=2 | 4.6 | 9.1 | 98.6 | 99.7 |

## 5. Support tickets (random splits R_s0-2, mean ± sd)

| | priority R | queue R |
|---|---|---|
| Word SVM (baseline) | 70.9 ± 0.1 | 70.7 ± 1.6 |
| Char SVM (baseline) | 58.6 ± 1.3 | 56.9 ± 1.7 |
| Word LR (baseline) | 70.3 ± 0.3 | 69.1 ± 1.6 |
| Word SVM (baseline) + class weights | 70.8 ± 0.4 | 70.9 ± 1.7 |
| TextCNN, random init | 64.5 ± 0.5 | 47.9 ± 1.2 |
| TextCNN, Word2Vec frozen | 57.8 ± 1.5 | 36.6 ± 1.7 |
| TextCNN, Word2Vec fine-tuned | 64.7 ± 0.5 | 44.8 ± 2.1 |
| TextCNN, FastText frozen | 58.4 ± 1.3 | 36.4 ± 1.5 |
| TextCNN, FastText fine-tuned | 64.6 ± 0.6 | 46.0 ± 1.8 |
| Word softmax regression | 72.7 ± 0.8 | 69.1 ± 2.3 |
| Word softmax regression + class weights | 72.2 ± 1.3 | 68.9 ± 0.9 |
| Word softmax regression + sqrt class weights | 72.6 ± 0.8 | 70.0 ± 1.5 |
| Word softmax regression + focal γ=1 | 72.4 ± 0.2 | 67.0 ± 2.0 |
| Word softmax regression + focal γ=2 | 72.5 ± 0.4 | 66.3 ± 1.5 |
| TextCNN, FastText fine-tuned + class weights | 65.4 ± 1.4 | 49.3 ± 3.2 |
| TextCNN, FastText fine-tuned + sqrt class weights | 64.5 ± 1.4 | 54.5 ± 2.6 |
| TextCNN, FastText fine-tuned + focal γ=1 | 64.7 ± 1.8 | 46.8 ± 2.8 |
| TextCNN, FastText fine-tuned + focal γ=2 | 64.6 ± 0.6 | 47.8 ± 3.7 |

## 6. Inference cost (BGL component, C, CPU)

ms per line (batched, one thread) and MB (model parameters + peak RSS growth during inference; empty for the LIBLINEAR baselines).

| | latency_ms | peak_mem_mb |
|---|---|---|
| BERT-base (m7) | 192.9 | 551 |
| Char LR (baseline) (m7) | 0.05096 | – |
| Char LR (baseline) (raw) | 0.05493 | – |
| Char softmax regression (m7) | 0.203 | 0.6144 |
| Char SVM (baseline) (m7) | 0.04699 | – |
| Char SVM (baseline) (raw) | 0.05828 | – |
| TextCNN, FastText fine-tuned (m7) | 0.4077 | 53.94 |
| TextCNN, FastText frozen (m7) | 0.4126 | 54.32 |
| TextCNN, FastText frozen (raw) | 0.4834 | 216.3 |
| TextCNN, random init (m7) | 0.4372 | 54.14 |
| TextCNN, Word2Vec fine-tuned (m7) | 0.397 | 58.36 |
| TextCNN, Word2Vec frozen (m7) | 0.4651 | 53.83 |
| TextCNN, Word2Vec frozen (raw) | 0.542 | 137.5 |
| Word LR (baseline) (m7) | 0.009398 | – |
| Word LR (baseline) (raw) | 0.01005 | – |
| Word softmax regression (m7) | 0.03016 | 0.2335 |
| Word SVM (baseline) (m7) | 0.008792 | – |
| Word SVM (baseline) (raw) | 0.009809 | – |

## 7. Sanity-check corpora (C, M7)

| | hdfs component | hdfs severity | hdfs_sessions anomaly | openstack component | openstack severity |
|---|---|---|---|---|---|
| Char LR (baseline) | 100.0 | 100.0 | 99.8 | 100.0 | 100.0 |
| Char SVM (baseline) | 100.0 | 100.0 | 99.8 | 100.0 | 100.0 |
| TextCNN, FastText fine-tuned | 100.0 | 100.0 | 90.3 | 100.0 | 75.0 |
| TextCNN, Word2Vec fine-tuned | 100.0 | 100.0 | 90.3 | 100.0 | 75.0 |
| Word LR (baseline) | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |
| Word SVM (baseline) | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |

