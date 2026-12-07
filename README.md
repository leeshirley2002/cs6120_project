# Hierarchical Incident Triage: shared data, split and evaluation pipeline

Xiaobai's track of the post-preliminary-report plan: everything the three model families
plug into, so that every number in the final paper comes from the same splits and the same
evaluator.

| Module | What it does |
|---|---|
| `triage/prepare.py` | Parses Loghub BGL / HDFS / OpenStack (Appendix B rules), builds the raw/M5/M7 views, runs Drain |
| `triage/masking.py` | The masking rules of Table 3 (M5 = proposal masks, M7 = + `<BLK>`, `<NUM>`) |
| `triage/drain.py` | Dependency-free Drain (depth 4, sim 0.5, placeholders ignored in the similarity); deterministic template ids |
| `triage/tickets.py` | Puts the support-ticket corpus in the same layout (closes the "merge tickets" open item) |
| `triage/sessions.py` | HDFS block sessions as a corpus (`hdfs_sessions`), sanity-check task |
| `triage/splits.py` | Frozen split files: R (random, 5 seeds), C (chronological), T (template-disjoint, 5 seeds) |
| `triage/evaluate.py` | **The** evaluator: line + type level, seen/unseen, open-set, appends to `results/results.csv` |
| `triage/data.py` | Type-level task datasets for any model + PyTorch loaders + placeholder registration |
| `triage/baselines.py` | TF-IDF + LR/SVM re-run on the new splits; the reference example of plugging a model in |
| `triage/check_loghub.py` | Checks parsing + Drain against Loghub's labelled 2k samples |
| `tests/` | `pytest -q`: synthetic corpus in the exact Loghub formats, plus the 2k-sample checks when `loghub-master/` is present (18 tests, ~7 s) |

## Setup

```bash
pip install -r requirements.txt          # numpy, pandas, scikit-learn (+ pyarrow recommended)
pytest -q                                # optional: checks everything on synthetic data
```

Put the data under `data/raw/` (any sub-folder; files are found by name):

* Loghub full logs, from Zenodo (the GitHub repo `loghub-master` only has 2,000-line samples):
  [BGL.zip](https://zenodo.org/records/8196385/files/BGL.zip?download=1) (709 MiB) -> `BGL.log`;
  [HDFS_v1.zip](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1) (1.47 GiB) -> `HDFS.log` + `anomaly_label.csv`;
  [OpenStack.tar.gz](https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1) (59 MiB) -> `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`
* Tickets: an export of `Tobi-Bueck/customer-support-tickets` (CSV / JSONL / Parquet with `subject, body, queue, priority, language`)

### Loghub's 2k samples (`loghub-master/`): checks and a dry run

The repo's `<System>_2k.log_structured.csv` files carry Loghub's hand-labelled templates, so
they are the one place we can check our parsing and templates against ground truth:

```bash
python -m triage.check_loghub --root loghub-master/loghub-master    # -> results/check_loghub/
```

| on the 2k samples | BGL | HDFS | OpenStack |
|---|---|---|---|
| header fields (message, component, level, BGL label) equal to Loghub's | 100% | 100% | 100% |
| true templates / our Drain templates | 120 / 107 | 14 / 16 | 43 / 35 |
| grouping accuracy, Drain on M7 | 0.971 | 0.998 | 0.839 |
| lines whose true template Drain splits apart (leak risk for T) | 0 | 5 | 0 |

Drain's remaining errors are merges of near-identical short messages (e.g. OpenStack's
"VM Paused" / "VM Resumed"), which make held-out template groups coarser but cannot leak a
template into both train and test. The full pipeline also runs on the samples (a dry run;
the numbers are not paper numbers - ~300 test lines):

```bash
TRIAGE_DATA=data_2k python -m triage.prepare --corpus all --sample --raw loghub-master/loghub-master
```
(PowerShell: `$env:TRIAGE_DATA="data_2k"` first.) Its splits and baseline results are in
`data_2k/` and `results_2k/results.csv`.

`TRIAGE_DATA=/some/where` moves the whole data folder (raw, processed, splits).

## Build once (Xiaobai), then share `data/processed` and `data/splits`

```bash
python -m triage.prepare --corpus all                # BGL ~1 min, HDFS a few min
python -m triage.tickets --input data/raw/tickets.csv
for c in bgl hdfs openstack tickets hdfs_sessions; do python -m triage.splits --corpus $c; done
python -m triage.baselines --corpus bgl --splits C "T_s*" --views m7 raw --cw   # baseline rows for every table
```

Each `prepare` writes `data/processed/<corpus>/stats.json` (line counts, unique messages per
view, templates, class counts) - compare with Table 1 of the report before going further.

**Splits are frozen.** Never rebuild a split after someone has reported on it
(`--overwrite` exists, don't); add seeds instead. The split manifest stores a fingerprint of the
events table, and loading a split against a different table fails loudly.

## Split protocols (70/15/15)

| Name | Protocol | Notes |
|---|---|---|
| `C` | chronological | primary protocol (report §6.1); first 70% of lines train |
| `T_s0..T_s4` | template-disjoint | whole Drain templates held out; stratified on the majority label of the fine task (BGL: alert type); see below |
| `R_s0..R_s4` | random stratified | kept only as the saturated reference |

Template-disjoint details, both decided after looking at what the split does on BGL-like data:

* Templates holding more than 2% of all lines (`--max-heldout-share`) always stay in train.
  A handful of routine templates carry most of the volume; when one landed in test, the test
  set's size swung ~30x between seeds and its line-level score was just that template's score.
* Label strata with fewer than 3 templates stay in train (same rule as R's "< 4 lines"), so
  very rare alert types are never in a T test set; they are covered by C and the open-set scores.
* HDFS (54 messages) has so few small templates that its T test sets are tiny (6 templates,
  0.3K-14K lines). The files exist so the code paths work, but don't report HDFS T numbers;
  HDFS is a sanity-check row under C.
* BGL T holds out 82 templates per seed (128-1,481 unique test messages, 30K-209K lines). Because
  alert types with < 3 templates stay in train, a T test set has only 5-9 alert classes:
  T measures generalisation to unseen templates of *known* classes; novel classes are C's job.

## How to plug a model in (Xinwei: TextCNN, Xiao: transformers)

```python
from triage.data import load_task, register_placeholders, make_torch_loaders
from triage.evaluate import write_predictions, evaluate, read_predictions

td = load_task("bgl", "severity", view="m7", split="C")   # type-level frames, see data.py
# td.train: msg_id, text, label, y, weight  (weight: each unique message sums to 1)
# td.val:   same, weight = number of lines  (so weighted metrics = line-level val metrics)
# td.test:  msg_id, text, n_lines           (no labels: the evaluator has them)

# transformers: placeholders as atomic tokens (report §4), then
register_placeholders(tokenizer, model)
train_dl, val_dl, test_dl = make_torch_loaders(
    td, lambda xs: tokenizer(xs, padding=True, truncation=True, max_length=128, return_tensors="pt"))
# use batch["weights"] in the loss: (loss_fn(logits, y, reduction="none") * w).sum() / w.sum()

# after predicting one label per td.test row:
write_predictions("preds/bgl/severity/C/bert_m7.csv.gz", td.test.msg_id, pred_labels,
                  conf=max_prob, probs=prob_matrix, classes=td.classes)
```

```bash
python -m triage.evaluate --corpus bgl --task severity --split C \
    --pred preds/bgl/severity/C/bert_m7.csv.gz --model bert-base --view m7 --loss focal2 \
    --latency-ms 1.8 --peak-mem-mb 2100 --per-class results/per_class/bert_sev_C.csv
```

Pass `conf` to get the novel-class AUROC and `probs` to get PR-AUC; without them those columns stay empty.

## Results file (`results/results.csv`, long format, one row per subset x level)

`run_id, time, corpus, task, split, protocol, seed, view, model, loss, subset, level,
n_lines, n_messages, n_classes, acc, macro_f1, bal_acc, pr_auc, f1_cap, novel_auroc,
latency_ms, peak_mem_mb, notes`

* `level`: `line` (every test line once) or `type` (every unique M7 message once; Table 5's type level)
* `subset`: `all`, `seen_msg` / `unseen_msg` (M7 message in train), `seen_tmpl` / `unseen_tmpl`
  (Drain template in train), `known_class` / `novel_class` (gold class in train)
* `f1_cap`: share of test classes that occur in train, the macro-F1 ceiling of a closed-set model
  (the report's "64% cap" for BGL alert type under C)
* `novel_auroc`: how well `1 - conf` flags lines of novel classes (open-set detection, §6.3)

Macro metrics average over classes present in the subset's gold labels, as in Table 10.
Typical pivot for a paper table:

```python
r = pd.read_csv("results/results.csv")
r.query("subset=='all' and level=='line'").pivot_table(
    index=["model", "view"], columns=["task", "protocol"], values="macro_f1", aggfunc="mean")
```

## Full-data build (4 Dec 2026)

`data/processed` and `data/splits` were built from the full Zenodo logs. Three fixes were needed
first (all covered by `pytest -q`, now 16 tests):

1. **`<NUM>` after a dot** (`masking.py`). The rule skipped any number preceded by `.`, so BGL's
   `generating core.304` (36% of all lines) stayed as 65,536 distinct M7 messages: 72,755 M7
   messages instead of the report's 7,118. A number after a dot is now masked unless a digit
   precedes the dot (`1.2.3` stays intact). Only these and 236 dotted counters
   (`tlb error.......0`) change.
2. **OpenStack tracebacks** (`prepare.py`). Lines without a `[request context]` were dropped
   (184 lines); the report keeps them. The context is now optional: 207,812 lines, 8 dropped.
3. **Memory** (`prepare.py`). Per-line columns are dictionary-encoded instead of one Python
   string per line and column. HDFS went out of memory above 6 GB before; it now peaks at
   4.5 GB (BGL 1.2 GB, OpenStack 0.2 GB). Output tables are byte-identical.

Check against Table 1 (`stats.json`):

| | BGL report / ours | HDFS report / ours | OpenStack report / ours |
|---|---|---|---|
| lines | 4,713,177 / same | 11,175,629 / same | 207,812 / same |
| unique raw | 358,045 / same | 10,335,015 / same | 139,781 / same |
| unique M5 | 258,335 / 258,407 | 5,308,461 / same | 87,286 / 87,729 |
| unique M7 | 7,118 / 7,137 | 54 / same | 427 / 432 |
| template groups | 713 / 725 | 54 / same | 75 / 80 |
| classes / majority share | all identical | all identical | all identical |
| C: test lines seen in train | 31.6% / 31.5% | 100% / 100% | 99.7% / 99.7% |

Drain templates: BGL 580, HDFS 47, OpenStack 55. The remaining M5/M7 gaps (< 1.2%) come from
small regex differences from the report's earlier masker. Baseline check against Table 10 (BGL, C):
all 12 raw-view and 11 of 12 M7 word/char x LR/SVM macro-F1 scores are identical; the exception is
M7 char-LR severity (80.7 vs 77.6). The class-weighted alert-type rows are ~6 points lower than the
report's (48-49 vs 54-55).

Baseline tables for the paper: `results/baseline_summary.md` (regenerate from `results/results.csv`).
Two findings the model tracks should know:

* **T is very noisy.** Over T_s0-4, BGL line-level macro-F1 has a standard deviation of 9-28 points
  (e.g. word-SVM alert 44-80, severity 38-99). Report T as mean +/- sd over all five seeds,
  preferably at type level, and compare models on the same seeds (paired), never on one seed.
* **Max-score confidence fails as an open-set detector.** Under C, every linear model's novel-class
  AUROC is 0.30-0.40 (below chance): lines of the 10 unseen alert types get *higher* confidence
  than known ones. Neural models should report `novel_auroc` too; a better open-set score
  (e.g. distance to training messages) is an open item.
* Raw view is only run on C (raw training sets are ~70x larger; one char model takes ~9 min).
  T baselines are M7 only, as the plan says.

## Status / next for this track

* [x] Parsers, masking, Drain, events tables; tickets and HDFS sessions in the same layout
* [x] R / C / T splits with manifests; shared evaluator; type-level loaders; linear baselines re-run script
* [x] Parsing and Drain checked against Loghub's labelled 2k samples; dry run of all steps on them
* [x] Full logs from Zenodo processed; `stats.json` checked against Table 1 (above)
* [x] Splits built for bgl, hdfs, openstack, hdfs_sessions (R_s0-4, C, T_s0-4). **Frozen from now on**
* [x] Baseline rows in `results/results.csv`: BGL C (m7, raw, cw) and T_s0-4 (m7, cw); OpenStack, HDFS, HDFS sessions C (m7)
* [ ] Tickets: put the export in `data/raw/tickets/`, then `python -m triage.tickets` and
  `python -m triage.splits --corpus tickets --protocols R --seeds 0 1 2 3 42`
* [ ] Share `data/processed` + `data/splits` with Xinwei and Xiao: `_xfer/data_build.tgz` (403 MB) holds
  both; checksums in `_xfer/build.md5` (`md5sum -c`) after `tar xzf`
* [ ] Decide on an extra Loghub system if BGL's ~700 templates make T too noisy (Thunderbird has expert alert tags like BGL, but is 29.6 GiB / 211M lines, so it would need a time window)

## Xinwei's track: dense models and class imbalance

| Module | What it does |
|---|---|
| `triage/losses.py` | CE, class weights (`cw`, same definition as the baselines' `+cw`; `cwsqrt`), focal loss (`focal1`, `focal2`) and combinations; type-level weighted, usable by any PyTorch model |
| `triage/embeddings.py` | Word2Vec / FastText (gensim, skip-gram, 100-d) trained on the **training split only**; FastText composes vectors for unseen test tokens, Word2Vec maps them to `<unk>` |
| `triage/textcnn.py` | TextCNN (widths 2-5, 100 filters each), embeddings random / Word2Vec / FastText, frozen or fine-tuned |
| `triage/softmax_tfidf.py` | Softmax regression on the baselines' TF-IDF features, so focal loss can be compared on the sparse family too (LIBLINEAR cannot use it) |
| `triage/finetune.py` | BERT / RoBERTa / CodeBERT under the same losses (the loss study only; placeholders registered as special tokens) |
| `triage/error_analysis.py` | Unseen-template error analysis on BGL C: which templates fail, error concentration, MONITOR / FAILURE shift, novel alert types |
| `triage/dense_report.py` | Summary tables: `results/dense_summary.md` and LaTeX tables in `paper/xinwei_tables.tex` |
| `scripts/run_xinwei.sh`, `scripts/run_xinwei_transformers.sh` | Every run behind the results (`run_xinwei.sh`: CPU; the BERT script needs one idle GPU, about 1.5 h on a V100; resumable with `--skip-done`). Latency is always measured on CPU (BERT: one local CPU run) |
| `tests/test_dense.py` | Losses, OOV handling, TextCNN / softmax / transformer end to end, error analysis on the synthetic corpus |

Results are kept apart from the shared file to avoid merge conflicts: `results/results_dense.csv`
(same columns as `results/results.csv`) and per-class P/R/F1 in `results/per_class_dense.csv`.
Model names: `textcnn-{rand,w2v,ft}[-frozen]`, `{word,char}-softmax`, `bert-base` (notes contain
`loss-study`); the `loss` column holds the loss. `train_seed=` in `notes` separates repeated runs.
Write-up material: `results/dense_summary.md`, `results/error_analysis.md`, `paper/xinwei_sections.tex`.

Decisions worth knowing:

* Embeddings never see validation or test text. Pre-training on the whole log would leak the unseen C / T
  templates into the vectors; general-domain vectors cover almost none of the log vocabulary.
* Class weights come from the type-level training mass (as `+cw`), normalised to mean 1 so every
  loss has the same scale. On BGL C a few classes have 1-2 training messages, so `cwsqrt` is
  included as a milder variant.
* Novel classes (C alert types with no training line) cannot be helped by any loss: read the loss
  comparison on `known_class` and per-class recall as well as on `all`.
* TextCNN latency is measured like the baselines' (20,000 test lines sampled by frequency,
  batched, one CPU thread, best of three); `peak_mem_mb` = parameters + peak RSS growth during inference.
