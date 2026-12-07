"""Pre-trained encoders under the class-imbalance losses (the transformer part of the loss study).

    python -m triage.finetune --corpus bgl --splits C --encoders bert --losses ce cw focal2

Fine-tunes BERT-base (uncased), RoBERTa-base or CodeBERT end to end with a linear head
(AutoModelForSequenceClassification), the mask placeholders registered as atomic special tokens
(triage.data.register_placeholders). AdamW, lr 2e-5, linear schedule with 10% warm-up, batch 32,
3 epochs (2 for tickets), the checkpoint with the best validation line-level macro-F1 is kept.
The loss is one of triage.losses (type-level weighted), so CE / class weights / focal rows are
directly comparable with the TextCNN and softmax-regression rows. Results go to
results/results_dense.csv (model = <encoder>-base, notes contain "loss-study").

This is the imbalance comparison only; the main transformer benchmark is a separate track.
Runs on CPU (slow) or GPU if available.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TaskData, load_task, make_torch_loaders, register_placeholders, val_macro_f1
from .evaluate import evaluate, read_predictions, write_predictions
from .io import TASKS, list_splits
from .losses import LossSpec, make_loss
from .textcnn import PER_CLASS, RESULTS, _PeakRSS, done_runs

ENCODERS = {"bert": "bert-base-uncased", "roberta": "roberta-base", "codebert": "microsoft/codebert-base"}


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_probs(model, loader, device) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for b in loader:
            ids = {k: v.to(device) for k, v in b.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            out.append(torch.softmax(model(**ids).logits.float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.num_labels), np.float32)


def run_one(td: TaskData, encoder: str, loss: str, seed: int = 0, results: str = RESULTS,
            per_class: str | None = PER_CLASS, preds_dir: Path = Path("preds"), epochs: int | None = None,
            lr: float = 2e-5, batch_size: int = 32, max_len: int | None = None, patience: int | None = None,
            cost: bool = True, log=print) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device()
    torch.set_num_threads(4)  # also on GPU: stay polite on a shared machine
    long_text = td.corpus in ("tickets", "hdfs_sessions")
    max_len = max_len or (128 if long_text else 64)
    epochs = epochs or (2 if long_text else 3)
    name = ENCODERS.get(encoder, encoder)  # short name or any Hugging Face model id
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(td.classes),
                                                               ignore_mismatched_sizes=True)
    register_placeholders(tok, model)
    model.to(dev)
    encode = lambda xs: tok(xs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    tr_dl, va_dl, te_dl = make_torch_loaders(td, encode, batch_size=batch_size, shuffle_seed=seed)
    loss_fn = make_loss(LossSpec.parse(loss), td.train["y"], td.train["weight"], len(td.classes))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(tr_dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    classes = np.asarray(td.classes)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for b in tr_dl:
            ids = {k: v.to(dev) for k, v in b.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            l = loss_fn(model(**ids).logits, b["labels"].to(dev), b["weights"].to(dev))
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        f1 = val_macro_f1(td, classes[predict_probs(model, va_dl, dev).argmax(1)]) if len(td.val) else 0.0
        log(f"  epoch {ep}: val macro-F1={f1:.4f}", flush=True)
        if f1 > best + 1e-6:
            best, best_ep, bad = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if patience and bad >= patience:
                break
    model.load_state_dict(best_state)
    probs = predict_probs(model, te_dl, dev)
    mname = f"{encoder}-base" if encoder in ENCODERS else encoder.split("/")[-1]
    out = Path(preds_dir) / td.corpus / td.task / td.split / f"{mname}_{td.view}_{loss}_s{seed}.csv.gz"
    write_predictions(out, td.test["msg_id"], classes[probs.argmax(1)], conf=probs.max(1), probs=probs,
                      classes=td.classes)

    # cost: 2,000 test lines sampled by frequency, batch 64, best of 3 (one thread on CPU)
    lat = mem = None
    if cost and len(td.test):
        texts = td.test.sample(n=2000, weights="n_lines", replace=True, random_state=0)["text"].tolist()
        if dev.type == "cpu":
            torch.set_num_threads(1)
        model.eval()
        best_t = np.inf
        with _PeakRSS() as rss, torch.no_grad():
            for _ in range(3):
                t = time.perf_counter()
                for i in range(0, len(texts), 64):
                    enc = {k: v.to(dev) for k, v in encode(texts[i:i + 64]).items()}
                    model(**enc)
                best_t = min(best_t, time.perf_counter() - t)
        if dev.type == "cpu":
            torch.set_num_threads(4)
        lat = 1000 * best_t / len(texts)
        mem = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20 + max(rss.mb, 0.0)
    tmp_pc = Path(per_class).with_suffix(".tmp.csv") if per_class else None
    res = evaluate(td.corpus, td.task, td.split, read_predictions(out), view=td.view, model=mname, loss=loss,
                   notes=f"loss-study train_seed={seed} epochs={epochs} ran={ep} best_epoch={best_ep} val_f1={best:.4f} "
                         f"lr={lr:g} max_len={max_len} device={dev.type}",
                   latency_ms=lat, peak_mem_mb=mem, results_path=results, per_class_path=tmp_pc, verbose=False)
    if tmp_pc:
        pc = pd.read_csv(tmp_pc)
        meta = res.iloc[0][["run_id", "corpus", "task", "split", "view", "model", "loss"]].to_dict()
        for i, (k, v) in enumerate(meta.items()):
            pc.insert(i, k, v)
        pc.insert(len(meta), "train_seed", seed)
        pc.to_csv(per_class, mode="a", header=not Path(per_class).exists(), index=False, float_format="%.4f")
        tmp_pc.unlink()
    row = res[(res.subset == "all") & (res.level == "line")].iloc[0]
    log(f"{td.corpus}/{td.task:9s} {td.split:6s} {td.view:3s} {mname:13s} {loss:9s} s{seed} best_ep={best_ep} "
        f"val={best:.3f} test macro-F1={row.macro_f1:.3f} acc={row.acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return row.to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["C"])
    ap.add_argument("--views", nargs="+", default=["m7"])
    ap.add_argument("--encoders", nargs="+", default=["bert"], choices=list(ENCODERS))
    ap.add_argument("--losses", nargs="+", default=["ce", "cw", "focal2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=None, help="default 3 (2 for tickets / sessions)")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--per-class", default=PER_CLASS)
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--patience", type=int, default=None, help="early stopping on validation macro-F1")
    ap.add_argument("--no-cost", action="store_true", help="skip the latency / memory measurement")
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
                for enc in a.encoders:
                    for loss in a.losses:
                        for seed in a.seeds:
                            if (a.corpus, task, split, view, f"{enc}-base", loss, seed) in done:
                                continue
                            td = td or load_task(a.corpus, task, view, split)
                            run_one(td, enc, loss, seed, a.results, a.per_class, a.preds_dir, epochs=a.epochs,
                                    patience=a.patience, cost=not a.no_cost)


if __name__ == "__main__":
    sys.exit(main())
