"""Linear TF-IDF baselines on the frozen splits (re-run of Section 5 / Appendix B).

    python -m triage.baselines --corpus bgl --tasks component severity alert \
        --splits C "T_s*" --views m7 raw --feats word char --clfs svm lr

Word: lowercased 1-2-grams, placeholders kept as single tokens. Char: 3-5-grams within word
boundaries. Sub-linear TF, L2 norm, no cut-off. Classifiers: one-vs-rest L2 logistic
regression and linear SVM (squared hinge), LIBLINEAR dual coordinate descent. C in {1, 10, 100}
chosen on validation line-level macro-F1. "+cw" = inverse class-frequency weights.
Each run writes preds/<corpus>/<task>/<split>/<model>_<view>.csv.gz and appends to
results/results.csv through triage.evaluate. This is also the reference example of how a
model plugs into the shared loader and evaluator.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .data import TaskData, load_task, val_macro_f1
from .evaluate import evaluate, write_predictions
from .io import TASKS, list_splits

TOKEN_PATTERN = r"(?u)<[a-z]+>|\b\w+\b"  # after lowercasing, <NUM> -> <num> stays one token
C_GRID = (1.0, 10.0, 100.0)


def make_vectorizer(feats: str) -> TfidfVectorizer:
    if feats == "word":
        return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=TOKEN_PATTERN,
                               sublinear_tf=True, norm="l2", dtype=np.float32)
    if feats == "char":
        return TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5),
                               sublinear_tf=True, norm="l2", dtype=np.float32)
    raise ValueError(feats)


class OvRLinear:
    """One-vs-rest wrapper that passes sample weights (sklearn's needs metadata routing)."""

    def __init__(self, clf: str, C: float, class_weight=None):
        self.clf, self.C, self.class_weight = clf, C, class_weight

    def _base(self):
        if self.clf == "svm":
            return LinearSVC(C=self.C, loss="squared_hinge", dual=True, max_iter=5000)
        return LogisticRegression(C=self.C, solver="liblinear", dual=True, max_iter=1000)

    def fit(self, X, y, w):
        self.classes_ = np.unique(y)
        cw = np.ones(len(y))
        if self.class_weight == "balanced":
            tot = np.bincount(y, w)
            cw = (w.sum() / (len(self.classes_) * tot[y]))
        self.models_ = []
        for c in self.classes_:
            yy = (y == c).astype(int)
            if yy.all() or not yy.any():
                self.models_.append(float(yy[0]))
                continue
            self.models_.append(self._base().fit(X, yy, sample_weight=w * cw))
        return self

    def scores(self, X) -> np.ndarray:
        cols = []
        for m in self.models_:
            if isinstance(m, float):
                cols.append(np.full(X.shape[0], 1e3 if m else -1e3))
            elif self.clf == "lr":
                cols.append(m.predict_proba(X)[:, 1])
            else:
                cols.append(m.decision_function(X))
        s = np.column_stack(cols)
        if self.clf == "lr":
            s = s / np.clip(s.sum(1, keepdims=True), 1e-12, None)
        return s


def run_one(td: TaskData, feats: str, clf: str, cw: bool, results: str, preds_dir: Path, notes: str = "",
            latency: bool = True, log=print) -> dict:
    t0 = time.time()
    vec = make_vectorizer(feats)
    Xtr = vec.fit_transform(td.train["text"])
    Xva, Xte = vec.transform(td.val["text"]), vec.transform(td.test["text"])
    y, w = td.train["y"].to_numpy(), td.train["weight"].to_numpy(dtype=float)
    best = None
    for C in C_GRID:
        m = OvRLinear(clf, C, "balanced" if cw else None).fit(Xtr, y, w)
        pv = np.asarray(td.classes)[m.classes_[m.scores(Xva).argmax(1)]] if len(td.val) else []
        f1 = val_macro_f1(td, pv) if len(td.val) else 0.0
        if best is None or f1 > best[0] + 1e-9:
            best = (f1, C, m)
    f1v, C, m = best
    s = m.scores(Xte)
    pred_idx = m.classes_[s.argmax(1)]
    probs = np.full((len(td.test), len(td.classes)), np.nan)
    probs[:, m.classes_] = s
    name = f"{feats}-{clf}{'+cw' if cw else ''}"

    lat = None
    if latency and len(td.test):
        sample = td.test.sample(n=min(20_000, len(td.test)), weights="n_lines", replace=True, random_state=0)["text"]
        best_t = min(_timed(lambda: m.scores(vec.transform(sample))) for _ in range(3))
        lat = 1000 * best_t / len(sample)

    out = preds_dir / td.corpus / td.task / td.split / f"{name}_{td.view}.csv.gz"
    write_predictions(out, td.test["msg_id"], np.asarray(td.classes)[pred_idx],
                      conf=s.max(1), probs=probs, classes=td.classes)
    res = evaluate(td.corpus, td.task, td.split, _read(out), view=td.view, model=name, loss="ce",
                   notes=(notes + f" C={C:g} val_f1={f1v:.4f}").strip(), latency_ms=lat,
                   results_path=results, verbose=False)
    row = res[(res.subset == "all") & (res.level == "line")].iloc[0]
    log(f"{td.corpus}/{td.task:9s} {td.split:6s} {td.view:3s} {name:13s} C={C:<5g} val={f1v:.3f} "
        f"test macro-F1={row.macro_f1:.3f} acc={row.acc:.3f}  ({time.time() - t0:.1f}s)")
    return row.to_dict()


def _timed(f):
    t = time.perf_counter()
    f()
    return time.perf_counter() - t


def _read(p):
    from .evaluate import read_predictions
    return read_predictions(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["C"], help="names or globs, e.g. C 'T_s*' 'R_s*'")
    ap.add_argument("--views", nargs="+", default=["m7"])
    ap.add_argument("--feats", nargs="+", default=["word", "char"])
    ap.add_argument("--clfs", nargs="+", default=["svm", "lr"])
    ap.add_argument("--cw", action="store_true", help="also run the class-weighted variants")
    ap.add_argument("--cw-only", action="store_true", help="run only the class-weighted variants")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--no-latency", action="store_true")
    a = ap.parse_args(argv)
    tasks = a.tasks or list(TASKS[a.corpus])
    names = list_splits(a.corpus)
    splits = [n for pat in a.splits for n in names if fnmatch.fnmatch(n, pat)]
    if not splits:
        sys.exit(f"no splits match {a.splits}; build them with `python -m triage.splits --corpus {a.corpus}`")
    for split in dict.fromkeys(splits):
        for task in tasks:
            for view in a.views:
                td = load_task(a.corpus, task, view, split)
                print(td.summary())
                for feats in a.feats:
                    for clf in a.clfs:
                        for cw in ([True] if a.cw_only else [False, True] if a.cw else [False]):
                            run_one(td, feats, clf, cw, a.results, a.preds_dir, latency=not a.no_latency)


if __name__ == "__main__":
    sys.exit(main())
