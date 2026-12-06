"""The sparse family under the imbalance losses: softmax regression on TF-IDF features.

    python -m triage.softmax_tfidf --corpus bgl --splits C "T_s*" --feats word char \
        --losses ce cw cwsqrt focal1 focal2

LIBLINEAR's LR/SVM (triage.baselines) only support (re-weighted) log / hinge losses, so focal
loss cannot be applied to them. To compare all loss variants on the sparse representation too,
this trains a multinomial logistic regression on exactly the baselines' TF-IDF features (word
1-2-grams / char 3-5-grams) in PyTorch: Adam (lr 0.01), batch 256, type-level weighted loss,
L2 penalty chosen on validation macro-F1 from {0, 1e-5, 1e-4}, early stopping (patience 3).
Model names: word-softmax, char-softmax. Results go to results/results_dense.csv.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import time
from pathlib import Path

import numpy as np

from .baselines import make_vectorizer
from .data import TaskData, load_task, val_macro_f1
from .evaluate import evaluate, read_predictions, write_predictions
from .io import TASKS, list_splits
from .losses import LossSpec, make_loss
from .textcnn import PER_CLASS, RESULTS, done_runs

L2_GRID = (0.0, 1e-5, 1e-4)


def _to_torch(X):
    import torch
    X = X.tocoo()
    idx = torch.as_tensor(np.vstack([X.row, X.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(X.data, dtype=torch.float32), X.shape)


def _scores(W, b, X, bs: int = 4096) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            out.append(torch.softmax(torch.sparse.mm(_to_torch(X[i:i + bs]), W) + b, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, W.shape[1]), np.float32)


def fit(td: TaskData, Xtr, Xva, loss: str, l2: float, seed: int = 0, max_epochs: int = 40, patience: int = 3):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K = len(td.classes)
    W = torch.zeros(Xtr.shape[1], K, requires_grad=True)
    b = torch.zeros(K, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.01)
    y = torch.as_tensor(td.train["y"].to_numpy(), dtype=torch.long)
    w = torch.as_tensor(td.train["weight"].to_numpy(dtype=np.float32))
    loss_fn = make_loss(LossSpec.parse(loss), td.train["y"], td.train["weight"], K)
    classes = np.asarray(td.classes)
    best, state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        for idx in np.array_split(rng.permutation(Xtr.shape[0]), max(1, Xtr.shape[0] // 256)):
            opt.zero_grad()
            logits = torch.sparse.mm(_to_torch(Xtr[idx]), W) + b
            l = loss_fn(logits, y[idx], w[idx]) + l2 * (W ** 2).sum()
            l.backward()
            opt.step()
        f1 = val_macro_f1(td, classes[_scores(W, b, Xva).argmax(1)]) if Xva.shape[0] else 0.0
        if f1 > best + 1e-6:
            best, bad, state = f1, 0, (W.detach().clone(), b.detach().clone())
        else:
            bad += 1
            if bad >= patience:
                break
    return state, best, epoch


def run_one(td: TaskData, feats: str, loss: str, seed: int = 0, results: str = RESULTS,
            per_class: str | None = PER_CLASS, preds_dir: Path = Path("preds"), log=print) -> dict:
    import pandas as pd
    t0 = time.time()
    vec = make_vectorizer(feats)
    Xtr = vec.fit_transform(td.train["text"]).tocsr()
    Xva, Xte = vec.transform(td.val["text"]).tocsr(), vec.transform(td.test["text"]).tocsr()
    best = None
    for l2 in L2_GRID:
        state, f1v, epochs = fit(td, Xtr, Xva, loss, l2, seed)
        if best is None or f1v > best[0] + 1e-9:
            best = (f1v, l2, state, epochs)
    f1v, l2, (W, b), epochs = best
    probs = _scores(W, b, Xte)
    name = f"{feats}-softmax"
    sample = td.test.sample(n=min(20_000, len(td.test)), weights="n_lines", replace=True, random_state=0)["text"]
    lat = None
    if len(td.test):
        import torch
        torch.set_num_threads(1)
        tt = []
        for _ in range(3):
            t = time.perf_counter()
            _scores(W, b, vec.transform(sample).tocsr())
            tt.append(time.perf_counter() - t)
        torch.set_num_threads(4)
        lat = 1000 * min(tt) / len(sample)
    out = Path(preds_dir) / td.corpus / td.task / td.split / f"{name}_{td.view}_{loss}_s{seed}.csv.gz"
    write_predictions(out, td.test["msg_id"], np.asarray(td.classes)[probs.argmax(1)],
                      conf=probs.max(1), probs=probs, classes=td.classes)
    mem = (W.numel() + b.numel()) * 4 / 2 ** 20
    tmp_pc = Path(per_class).with_suffix(".tmp.csv") if per_class else None
    res = evaluate(td.corpus, td.task, td.split, read_predictions(out), view=td.view, model=name, loss=loss,
                   notes=f"train_seed={seed} l2={l2:g} epochs={epochs} val_f1={f1v:.4f}", latency_ms=lat,
                   peak_mem_mb=mem, results_path=results, per_class_path=tmp_pc, verbose=False)
    if tmp_pc:
        pc = pd.read_csv(tmp_pc)
        meta = res.iloc[0][["run_id", "corpus", "task", "split", "view", "model", "loss"]].to_dict()
        for i, (k, v) in enumerate(meta.items()):
            pc.insert(i, k, v)
        pc.insert(len(meta), "train_seed", seed)
        pc.to_csv(per_class, mode="a", header=not Path(per_class).exists(), index=False, float_format="%.4f")
        tmp_pc.unlink()
    row = res[(res.subset == "all") & (res.level == "line")].iloc[0]
    log(f"{td.corpus}/{td.task:9s} {td.split:6s} {td.view:3s} {name:13s} {loss:9s} l2={l2:<6g} val={f1v:.3f} "
        f"test macro-F1={row.macro_f1:.3f} acc={row.acc:.3f} ({time.time() - t0:.0f}s)")
    return row.to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["C"])
    ap.add_argument("--views", nargs="+", default=["m7"])
    ap.add_argument("--feats", nargs="+", default=["word"])
    ap.add_argument("--losses", nargs="+", default=["ce", "cw", "cwsqrt", "focal1", "focal2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--per-class", default=PER_CLASS)
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args(argv)
    tasks = a.tasks or list(TASKS[a.corpus])
    names = list_splits(a.corpus)
    splits = [n for pat in a.splits for n in names if fnmatch.fnmatch(n, pat)]
    if not splits:
        sys.exit(f"no splits match {a.splits}")
    done = done_runs(a.results) if a.skip_done else set()
    for split in dict.fromkeys(splits):
        for task in tasks:
            for view in a.views:
                td = None
                for feats in a.feats:
                    for loss in a.losses:
                        for seed in a.seeds:
                            if (a.corpus, task, split, view, f"{feats}-softmax", loss, seed) in done:
                                continue
                            td = td or load_task(a.corpus, task, view, split)
                            run_one(td, feats, loss, seed, a.results, a.per_class, a.preds_dir)


if __name__ == "__main__":
    sys.exit(main())
