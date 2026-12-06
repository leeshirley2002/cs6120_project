"""TextCNN (Kim, 2014) over static word embeddings, on the shared loaders and evaluator.

    python -m triage.textcnn --corpus bgl --tasks component severity alert \
        --splits C "T_s*" --views m7 --embs w2v ft --modes finetune frozen --losses ce

Model: embedding (100-d, Word2Vec / FastText trained on the training split, or random), 1-d
convolutions of widths 2,3,4,5 with 100 filters each, ReLU, max-over-time pooling, dropout 0.5,
linear layer. Adam (lr 1e-3), batch 64, type-level weighted loss (triage.losses), early stopping
on validation line-level macro-F1 (patience 4). "frozen" keeps the embedding fixed, "finetune"
updates it.

Each run writes preds/<corpus>/<task>/<split>/<model>_<view>_<loss>_s<seed>.csv.gz, appends to
results/results_dense.csv through triage.evaluate (model = textcnn-<emb>[-frozen]) and adds
per-class rows to results/per_class_dense.csv. --skip-done resumes an interrupted grid.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TaskData, load_task, make_torch_loaders, val_macro_f1
from .embeddings import build_vocab, cached_vectors, oov_rate, tokenize
from .evaluate import evaluate, read_predictions, write_predictions
from .io import TASKS, list_splits
from .losses import LossSpec, make_loss

RESULTS = "results/results_dense.csv"
PER_CLASS = "results/per_class_dense.csv"
WIDTHS = (2, 3, 4, 5)


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_model(emb: np.ndarray, n_classes: int, freeze: bool, n_filters: int = 100, dropout: float = 0.5):
    torch, nn, F = _torch()

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.as_tensor(emb), freeze=freeze, padding_idx=0)
            self.convs = nn.ModuleList(nn.Conv1d(emb.shape[1], n_filters, k) for k in WIDTHS)
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(n_filters * len(WIDTHS), n_classes)

        def forward(self, input_ids):
            e = self.emb(input_ids).transpose(1, 2)               # (B, d, L)
            h = [F.relu(c(e)).max(dim=2).values for c in self.convs]
            return self.fc(self.drop(torch.cat(h, dim=1)))

    return TextCNN()


def make_encoder(vocab, max_len: int):
    torch, _, _ = _torch()
    min_len = max(WIDTHS)

    def encode(texts):
        ids = [vocab.ids(tokenize(t))[:max_len] or [1] for t in texts]
        L = max(min_len, max(len(x) for x in ids))
        out = np.zeros((len(ids), L), dtype=np.int64)
        for i, x in enumerate(ids):
            out[i, :len(x)] = x
        return {"input_ids": torch.as_tensor(out)}

    return encode


def predict_probs(model, loader) -> np.ndarray:
    torch, _, F = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for b in loader:
            out.append(F.softmax(model(b["input_ids"]), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.fc.out_features), np.float32)


def train(td: TaskData, emb: np.ndarray, encode, freeze: bool, loss: str, seed: int = 0,
          max_epochs: int = 30, patience: int = 4, batch_size: int = 64, lr: float = 1e-3,
          min_steps: int = 50, log=print):
    """An "epoch" (one validation check) is at least `min_steps` optimizer steps: tiny training sets
    (HDFS has 52 unique M7 messages, OpenStack 293) are passed over several times, otherwise early
    stopping would fire after a handful of updates. BGL and tickets have >= 53 batches, unaffected."""
    torch, _, _ = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(emb, len(td.classes), freeze)
    loss_fn = make_loss(LossSpec.parse(loss), td.train["y"], td.train["weight"], len(td.classes))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    tr_dl, va_dl, te_dl = make_torch_loaders(td, encode, batch_size=batch_size, shuffle_seed=seed)
    passes = max(1, -(-min_steps // max(len(tr_dl), 1)))
    classes = np.asarray(td.classes)
    best, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for b in (b for _ in range(passes) for b in tr_dl):
            opt.zero_grad()
            l = loss_fn(model(b["input_ids"]), b["labels"], b["weights"])
            l.backward()
            opt.step()
        f1 = val_macro_f1(td, classes[predict_probs(model, va_dl).argmax(1)]) if len(td.val) else 0.0
        if f1 > best + 1e-6:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, te_dl, best, epoch


class _PeakRSS:
    """Peak resident memory (MB) above the level at entry, sampled every 5 ms."""

    def __enter__(self):
        import psutil
        self.p = psutil.Process()
        self.base = self.peak = self.p.memory_info().rss
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.005)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()
        self.mb = (self.peak - self.base) / 2 ** 20


def measure_cost(model, td: TaskData, encode, n: int = 20_000) -> tuple[float, float]:
    """(ms per line, MB): batched encode+forward on n test lines sampled by frequency, one
    thread, best of three; MB = model parameters + peak RSS growth during inference."""
    torch, _, _ = _torch()
    if not len(td.test):
        return np.nan, np.nan
    texts = td.test.sample(n=n, weights="n_lines", replace=True, random_state=0)["text"].tolist()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    best = np.inf
    with _PeakRSS() as mem, torch.no_grad():
        for _ in range(3):
            t0 = time.perf_counter()
            for i in range(0, len(texts), 512):
                model(encode(texts[i:i + 512])["input_ids"])
            best = min(best, time.perf_counter() - t0)
    torch.set_num_threads(threads)
    params_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20
    return 1000 * best / len(texts), params_mb + max(mem.mb, 0.0)


def model_name(kind: str, freeze: bool) -> str:
    return f"textcnn-{kind}" + ("-frozen" if freeze and kind != "rand" else "")


def run_one(td: TaskData, kind: str, freeze: bool, loss: str, seed: int = 0, dim: int = 100,
            results: str = RESULTS, per_class: str | None = PER_CLASS, preds_dir: Path = Path("preds"),
            max_len: int | None = None, max_epochs: int | None = None, cost: bool = True, log=print) -> dict:
    torch, _, _ = _torch()
    t0 = time.time()
    torch.set_num_threads(4)
    long_text = td.corpus in ("tickets", "hdfs_sessions")
    big = len(td.train) > 50_000 or long_text
    max_len = max_len or (256 if long_text else 64)
    max_epochs = max_epochs or (12 if big else 30)
    train_texts = td.train.drop_duplicates("msg_id")["text"].tolist()
    other = pd.concat([td.val["text"], td.test["text"]]).tolist()
    kv = None
    if kind != "rand":
        kv = cached_vectors(td.corpus, td.view, td.split, kind, [tokenize(t) for t in train_texts], dim, seed=0)
    vocab, emb = build_vocab(train_texts, other, kind, kv, dim, seed)
    encode = make_encoder(vocab, max_len)
    model, te_dl, f1v, epochs = train(td, emb, encode, freeze and kind != "rand", loss, seed,
                                      max_epochs=max_epochs, batch_size=128 if big else 64)
    probs = predict_probs(model, te_dl)
    name = model_name(kind, freeze)
    out = Path(preds_dir) / td.corpus / td.task / td.split / f"{name}_{td.view}_{loss}_s{seed}.csv.gz"
    write_predictions(out, td.test["msg_id"], np.asarray(td.classes)[probs.argmax(1)],
                      conf=probs.max(1), probs=probs, classes=td.classes)
    lat, mem = measure_cost(model, td, encode) if cost else (None, None)
    notes = (f"train_seed={seed} epochs={epochs} val_f1={f1v:.4f} dim={dim} max_len={max_len} "
             f"test_oov={oov_rate(train_texts, td.test['text']):.3f}")
    tmp_pc = Path(per_class).with_suffix(".tmp.csv") if per_class else None
    res = evaluate(td.corpus, td.task, td.split, read_predictions(out), view=td.view, model=name, loss=loss,
                   notes=notes, latency_ms=lat, peak_mem_mb=mem, results_path=results,
                   per_class_path=tmp_pc, verbose=False)
    if tmp_pc:
        pc = pd.read_csv(tmp_pc)
        meta = res.iloc[0][["run_id", "corpus", "task", "split", "view", "model", "loss"]].to_dict()
        for i, (k, v) in enumerate(meta.items()):
            pc.insert(i, k, v)
        pc.insert(len(meta), "train_seed", seed)
        pc.to_csv(per_class, mode="a", header=not Path(per_class).exists(), index=False, float_format="%.4f")
        tmp_pc.unlink()
    row = res[(res.subset == "all") & (res.level == "line")].iloc[0]
    log(f"{td.corpus}/{td.task:9s} {td.split:6s} {td.view:3s} {name:18s} {loss:9s} s{seed} ep={epochs:2d} "
        f"val={f1v:.3f} test macro-F1={row.macro_f1:.3f} acc={row.acc:.3f} ({time.time() - t0:.0f}s)")
    return row.to_dict()


def done_runs(results: str) -> set:
    p = Path(results)
    if not p.exists():
        return set()
    r = pd.read_csv(p, usecols=["corpus", "task", "split", "view", "model", "loss", "subset", "level", "notes"])
    r = r[(r.subset == "all") & (r.level == "line")]
    seed = r["notes"].astype(str).str.extract(r"train_seed=(\d+)")[0].fillna("0").astype(int)
    return set(zip(r.corpus, r.task, r.split, r.view, r.model, r.loss, seed))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["C"], help="names or globs, e.g. C 'T_s*' 'R_s*'")
    ap.add_argument("--views", nargs="+", default=["m7"])
    ap.add_argument("--embs", nargs="+", default=["w2v", "ft"], choices=["w2v", "ft", "rand"])
    ap.add_argument("--modes", nargs="+", default=["finetune", "frozen"], choices=["finetune", "frozen"])
    ap.add_argument("--losses", nargs="+", default=["ce"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--per-class", default=PER_CLASS)
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--no-cost", action="store_true", help="skip latency / memory measurement")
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
                for kind in a.embs:
                    for mode in (["finetune"] if kind == "rand" else a.modes):
                        freeze = mode == "frozen"
                        for loss in a.losses:
                            for seed in a.seeds:
                                key = (a.corpus, task, split, view, model_name(kind, freeze), loss, seed)
                                if key in done:
                                    continue
                                td = td or load_task(a.corpus, task, view, split)
                                run_one(td, kind, freeze, loss, seed, results=a.results, per_class=a.per_class,
                                        preds_dir=a.preds_dir, cost=not a.no_cost)


if __name__ == "__main__":
    sys.exit(main())
