"""The one evaluator every model reports through.

    python -m triage.evaluate --corpus bgl --task severity --split C \
        --pred preds/bgl_severity_C_word-svm_m7.csv.gz --model word-svm --view m7 --loss ce

Predictions file (CSV, optionally .gz) - one row per test line OR per unique message:
    row_id  | msg_id      index into events, or id of the message in --key-view (default --view)
    pred                  predicted label (string)
    conf      optional    confidence of `pred` (max probability / score); enables novel-class AUROC
    p::<label> optional   one score column per class; enables PR-AUC
Predicting once per unique message (`msg_id`) and letting the evaluator expand to lines is
much cheaper, and gives identical line-level numbers.

Metrics (as in Table 10): accuracy, macro-F1 and balanced accuracy over the classes present
in the gold labels of the subset, macro PR-AUC (one-vs-rest average precision; a class the
model has no score for gets a constant score). Each is reported
  at two levels: line  (every test line counts once)
                 type  (every unique M7 message counts once: line weight 1/occurrences)
  on subsets:   all | seen_msg / unseen_msg (M7 message occurs in train)
                    | seen_tmpl / unseen_tmpl (Drain template occurs in train)
                    | known_class / novel_class (gold class occurs in train)
plus open-set numbers: f1_cap (share of test classes seen in training: the best macro-F1 a
closed-set model can reach) and novel_auroc (how well 1-conf separates novel-class lines).

One row per (subset, level) is appended to the shared results CSV (default results/results.csv).
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .io import TASKS, TEST, TRAIN, load_events, load_split, splits_dir
from . import sessions  # noqa: F401  (registers hdfs_sessions)

RESULT_COLUMNS = [
    "run_id", "time", "corpus", "task", "split", "protocol", "seed", "view", "model", "loss",
    "subset", "level", "n_lines", "n_messages", "n_classes",
    "acc", "macro_f1", "bal_acc", "pr_auc", "f1_cap", "novel_auroc",
    "latency_ms", "peak_mem_mb", "notes",
]
SUBSETS = ["all", "seen_msg", "unseen_msg", "seen_tmpl", "unseen_tmpl", "known_class", "novel_class"]
PROB_PREFIX = "p::"


# ----------------------------------------------------------------------------- metrics
def classification_metrics(gold: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> dict:
    """gold/pred: int codes. Macro metrics average over classes present in `gold` (sklearn's
    f1_score(labels=present, average='macro', sample_weight=w) and the matching balanced accuracy)."""
    if w is None:
        w = np.ones(len(gold))
    if len(gold) == 0:
        return {"acc": np.nan, "macro_f1": np.nan, "bal_acc": np.nan, "n_classes": 0}
    k = int(max(gold.max(), pred.max())) + 1
    hit = gold == pred
    tp = np.bincount(gold[hit], w[hit], minlength=k)
    support = np.bincount(gold, w, minlength=k)
    predicted = np.bincount(pred, w, minlength=k)
    present = np.flatnonzero(np.bincount(gold, minlength=k) > 0)
    fn, fp = support - tp, predicted - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    rec = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    return {"acc": float(w[hit].sum() / w.sum()), "macro_f1": float(f1[present].mean()),
            "bal_acc": float(rec[present].mean()), "n_classes": int(len(present))}


def per_class_table(gold, pred, classes, w=None) -> pd.DataFrame:
    w = np.ones(len(gold)) if w is None else w
    k = len(classes)
    hit = gold == pred
    tp = np.bincount(gold[hit], w[hit], minlength=k)
    sup = np.bincount(gold, w, minlength=k)
    prd = np.bincount(pred, w, minlength=k)
    prec = np.divide(tp, prd, out=np.zeros(k), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return pd.DataFrame({"label": classes, "support": sup, "predicted": prd, "precision": prec,
                         "recall": rec, "f1": f1}).query("support > 0 or predicted > 0")


def macro_pr_auc(gold: np.ndarray, scores: np.ndarray | None, w: np.ndarray) -> float:
    """scores: (n, n_classes) aligned with class codes; NaN column = no score for that class."""
    if scores is None or len(gold) == 0:
        return np.nan
    from sklearn.metrics import average_precision_score
    aps = []
    for c in np.unique(gold):
        y = gold == c
        s = scores[:, c]
        if np.isnan(s).all():
            aps.append(float(w[y].sum() / w.sum()))  # constant score -> AP = prevalence
        else:
            aps.append(average_precision_score(y, np.nan_to_num(s, nan=-np.inf), sample_weight=w))
    return float(np.mean(aps))


def novelty_auroc(is_novel: np.ndarray, conf: np.ndarray | None, w: np.ndarray) -> float:
    if conf is None or is_novel.all() or not is_novel.any():
        return np.nan
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(is_novel, -conf, sample_weight=w))


# ----------------------------------------------------------------------------- predictions I/O
def write_predictions(path, ids, preds, *, id_col: str = "msg_id", conf=None, probs=None, classes=None) -> Path:
    """Write a predictions file in the shared format. `probs`: (n, len(classes)) scores."""
    if id_col not in ("msg_id", "row_id"):
        raise ValueError("id_col must be msg_id or row_id")
    df = pd.DataFrame({id_col: np.asarray(ids), "pred": np.asarray(preds).astype(str)})
    if conf is not None:
        df["conf"] = np.asarray(conf, dtype=float)
    if probs is not None:
        if classes is None or np.shape(probs)[1] != len(classes):
            raise ValueError("probs needs one column per entry of `classes`")
        df = pd.concat([df, pd.DataFrame(np.asarray(probs, dtype=float),
                                         columns=[PROB_PREFIX + str(c) for c in classes])], axis=1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def read_predictions(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"pred": str}, keep_default_na=False, na_values={"conf": [""]})


# ----------------------------------------------------------------------------- evaluation
def evaluate(corpus: str, task: str, split: str, preds: pd.DataFrame, *, view: str = "m7",
             key_view: str | None = None, model: str = "", loss: str = "", notes: str = "",
             latency_ms: float | None = None, peak_mem_mb: float | None = None,
             results_path: str | Path | None = "results/results.csv", per_class_path=None,
             events: pd.DataFrame | None = None, verbose: bool = True) -> pd.DataFrame:
    label_col = TASKS[corpus][task]
    key_view = key_view or view
    cols = list(dict.fromkeys([label_col, "m7_id", "tmpl_id", f"{key_view}_id"]))
    ev = events if events is not None else load_events(corpus, columns=cols)
    assign = load_split(corpus, split, ev)
    test = np.flatnonzero(assign == TEST)
    train = assign == TRAIN

    # align predictions with test lines
    if "row_id" in preds.columns:
        p = preds.drop_duplicates("row_id").set_index("row_id").reindex(test)
    elif "msg_id" in preds.columns:
        p = preds.drop_duplicates("msg_id").set_index("msg_id").reindex(ev[f"{key_view}_id"].to_numpy()[test])
    else:
        raise ValueError("predictions need a row_id or msg_id column")
    missing = p["pred"].isna().sum()
    if missing:
        raise ValueError(f"{missing:,} of {len(test):,} test lines have no prediction "
                         f"(check --key-view / that you predicted every test message)")

    gold_s = ev[label_col].astype(str).to_numpy()
    train_classes = set(np.unique(gold_s[train]))
    pred_s = p["pred"].astype(str).to_numpy()
    prob_cols = [c for c in p.columns if c.startswith(PROB_PREFIX)]
    classes = sorted(set(np.unique(gold_s[test])) | set(np.unique(pred_s)) | train_classes
                     | {c[len(PROB_PREFIX):] for c in prob_cols})
    code = {c: i for i, c in enumerate(classes)}
    gold = pd.Series(gold_s[test]).map(code).to_numpy()
    pred = pd.Series(pred_s).map(code).to_numpy()
    scores = None
    if prob_cols:
        scores = np.full((len(test), len(classes)), np.nan)
        for c in prob_cols:
            scores[:, code[c[len(PROB_PREFIX):]]] = p[c].to_numpy(dtype=float)
    conf = p["conf"].to_numpy(dtype=float) if "conf" in p.columns and p["conf"].notna().all() else None

    m7 = ev["m7_id"].to_numpy()
    tm = ev["tmpl_id"].to_numpy()
    seen_msg = np.isin(m7[test], np.unique(m7[train]))
    seen_tmpl = np.isin(tm[test], np.unique(tm[train]))
    known = np.isin(gold_s[test], list(train_classes))
    masks = {"all": np.ones(len(test), bool), "seen_msg": seen_msg, "unseen_msg": ~seen_msg,
             "seen_tmpl": seen_tmpl, "unseen_tmpl": ~seen_tmpl, "known_class": known, "novel_class": ~known}

    man_path = splits_dir(corpus) / f"{split}.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    run_id = uuid.uuid4().hex[:10]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    present_all = set(np.unique(gold_s[test]))
    f1_cap = len(present_all & train_classes) / max(1, len(present_all))

    rows = []
    for subset in SUBSETS:
        mk = masks[subset]
        if not mk.any():
            continue
        g, pr, msg = gold[mk], pred[mk], m7[test][mk]
        cnt = pd.Series(msg).map(pd.Series(msg).value_counts()).to_numpy()
        for level, w in (("line", np.ones(mk.sum())), ("type", 1.0 / cnt)):
            r = classification_metrics(g, pr, w)
            r["pr_auc"] = macro_pr_auc(g, scores[mk] if scores is not None else None, w)
            r["novel_auroc"] = novelty_auroc(~known, conf, w) if subset == "all" else np.nan
            r["f1_cap"] = f1_cap if subset == "all" else np.nan
            rows.append({"run_id": run_id, "time": now, "corpus": corpus, "task": task, "split": split,
                         "protocol": man.get("protocol", split.split("_")[0]), "seed": man.get("seed", ""),
                         "view": view, "model": model, "loss": loss, "subset": subset, "level": level,
                         "n_lines": int(mk.sum()), "n_messages": int(len(np.unique(msg))),
                         "latency_ms": latency_ms, "peak_mem_mb": peak_mem_mb, "notes": notes, **r})
    out = pd.DataFrame(rows)[RESULT_COLUMNS]

    if results_path:
        append_results(out, results_path)
    if per_class_path:
        lvl = per_class_table(gold, pred, classes)
        lvl.insert(0, "in_train", lvl["label"].isin(train_classes))
        Path(per_class_path).parent.mkdir(parents=True, exist_ok=True)
        lvl.to_csv(per_class_path, index=False, float_format="%.4f")
    if verbose:
        show = out.pivot_table(index="subset", columns="level", values=["n_lines", "acc", "macro_f1"],
                               sort=False)
        print(f"{corpus}/{task} split={split} model={model} view={view} loss={loss}  "
              f"f1_cap={f1_cap:.3f}  novel_auroc={out['novel_auroc'].iloc[0]:.3f}  run_id={run_id}")
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
            print(show)
    return out


def append_results(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if header != RESULT_COLUMNS:
            raise ValueError(f"{path} has different columns; start a new results file")
        df.to_csv(path, mode="a", header=False, index=False, float_format="%.6g")
    else:
        df.to_csv(path, index=False, float_format="%.6g")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--view", default="m7", choices=["raw", "m5", "m7"])
    ap.add_argument("--key-view", default=None, help="view of msg_id in the predictions (default --view)")
    ap.add_argument("--loss", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--latency-ms", type=float, default=None)
    ap.add_argument("--peak-mem-mb", type=float, default=None)
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--per-class", default=None, help="also write per-class P/R/F1 here")
    a = ap.parse_args(argv)
    evaluate(a.corpus, a.task, a.split, read_predictions(a.pred), view=a.view, key_view=a.key_view,
             model=a.model, loss=a.loss, notes=a.notes, latency_ms=a.latency_ms,
             peak_mem_mb=a.peak_mem_mb, results_path=a.results, per_class_path=a.per_class)


if __name__ == "__main__":
    sys.exit(main())
