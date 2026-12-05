"""Task datasets for every model family (sparse, TextCNN, transformers).

    from triage.data import load_task
    td = load_task("bgl", "severity", view="m7", split="C")
    td.train   # one row per (message, label): msg_id, text, label, y, weight, n_lines
    td.val     # same layout; weight = n_lines, so weighted metrics = line-level val metrics
    td.test    # one row per unique test message: msg_id, text, n_lines   (no labels on purpose)
    td.classes # label vocabulary = classes seen in train (index = y)

Training is type-level, as in the preliminary report (Appendix B): each unique message has
total weight 1, split among its labels in proportion to their frequency. Pass
weighting="line" to weight by occurrences instead.

Predict once per row of td.test and write the result with
triage.evaluate.write_predictions(path, td.test.msg_id, preds, conf=..., probs=..., classes=td.classes).

PyTorch: `make_torch_loaders(td, encode, batch_size)` wraps the same frames;
`register_placeholders(tokenizer, model)` adds <NUM>, <IP>, ... as atomic tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .io import TASKS, TEST, TRAIN, VAL, load_events, load_messages, load_split
from .masking import PLACEHOLDERS
from . import sessions  # noqa: F401


@dataclass
class TaskData:
    corpus: str
    task: str
    view: str
    split: str
    classes: list
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def class_to_id(self) -> dict:
        return {c: i for i, c in enumerate(self.classes)}

    def summary(self) -> str:
        return (f"{self.corpus}/{self.task} view={self.view} split={self.split}: "
                f"{self.train.msg_id.nunique():,} train / {self.val.msg_id.nunique():,} val / "
                f"{len(self.test):,} test messages, {len(self.classes)} train classes")


def _pairs(ev: pd.DataFrame, mask: np.ndarray, id_col: str, label_col: str) -> pd.DataFrame:
    sub = ev.loc[mask, [id_col, label_col]]
    g = sub.groupby([id_col, label_col], observed=True, sort=False).size().rename("n").reset_index()
    g.columns = ["msg_id", "label", "n"]
    g["label"] = g["label"].astype(str)
    g["n_lines"] = g.groupby("msg_id")["n"].transform("sum")
    return g


def load_task(corpus: str, task: str, view: str = "m7", split: str = "C", weighting: str = "type",
              max_train_per_template: int | None = None, seed: int = 0) -> TaskData:
    label_col = TASKS[corpus][task]
    id_col = f"{view}_id"
    ev = load_events(corpus, columns=list(dict.fromkeys([label_col, id_col, "m7_id", "tmpl_id"])))
    assign = load_split(corpus, split, ev)

    tr = _pairs(ev, assign == TRAIN, id_col, label_col)
    if max_train_per_template:
        tmpl = ev.loc[assign == TRAIN].groupby(id_col)["tmpl_id"].first()
        msgs = pd.DataFrame({"msg_id": tmpl.index, "tmpl": tmpl.values})
        keep = (msgs.sample(frac=1.0, random_state=seed).groupby("tmpl").head(max_train_per_template)["msg_id"])
        tr = tr[tr["msg_id"].isin(set(keep))]
    tr["weight"] = tr["n"] / tr["n_lines"] if weighting == "type" else tr["n"].astype(float)
    va = _pairs(ev, assign == VAL, id_col, label_col)
    va["weight"] = va["n"].astype(float)
    te = ev.loc[assign == TEST, id_col].value_counts(sort=False).rename_axis("msg_id").rename("n_lines").reset_index()

    classes = sorted(tr["label"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    tr["y"] = tr["label"].map(cid)
    va["y"] = va["label"].map(cid).fillna(-1).astype(int)  # -1: class unseen in train

    texts = load_messages(corpus, view)
    for df in (tr, va, te):
        df["text"] = texts.reindex(df["msg_id"].to_numpy()).to_numpy()
    cols = ["msg_id", "text", "label", "y", "weight", "n_lines"]
    return TaskData(corpus, task, view, split, classes, tr[cols].reset_index(drop=True),
                    va[cols].reset_index(drop=True), te[["msg_id", "text", "n_lines"]].reset_index(drop=True))


def val_macro_f1(td: TaskData, pred_labels) -> float:
    """Line-level macro-F1 on the validation split for predictions aligned with td.val rows."""
    from .evaluate import classification_metrics
    classes = sorted(set(td.val["label"]) | set(map(str, pred_labels)))
    code = {c: i for i, c in enumerate(classes)}
    g = td.val["label"].map(code).to_numpy()
    p = pd.Series(pred_labels).astype(str).map(code).to_numpy()
    return classification_metrics(g, p, td.val["weight"].to_numpy())["macro_f1"]


# ----------------------------------------------------------------------------- PyTorch helpers
def special_tokens() -> list[str]:
    return list(PLACEHOLDERS)


def register_placeholders(tokenizer, model=None) -> int:
    """Add the placeholders as atomic special tokens (Section 4: otherwise <NUM> is split)."""
    n = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens()})
    if model is not None and n:
        model.resize_token_embeddings(len(tokenizer))
    return n


def make_torch_loaders(td: TaskData, encode, batch_size: int = 64, num_workers: int = 0, shuffle_seed: int = 0):
    """encode(list[str]) -> dict of tensors (e.g. a HF tokenizer with return_tensors='pt').
    Batches: dict(**encoded, labels, weights, msg_id). Val/test batches keep row order."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class _DS(Dataset):
        def __init__(self, df, has_y):
            self.text = df["text"].tolist()
            self.msg = df["msg_id"].to_numpy()
            self.y = df["y"].to_numpy() if has_y else np.full(len(df), -1)
            self.w = df["weight"].to_numpy(dtype=np.float32) if has_y else np.ones(len(df), np.float32)

        def __len__(self):
            return len(self.text)

        def __getitem__(self, i):
            return self.text[i], self.y[i], self.w[i], self.msg[i]

    def collate(batch):
        text, y, w, m = zip(*batch)
        enc = dict(encode(list(text)))
        enc["labels"] = torch.as_tensor(np.array(y), dtype=torch.long)
        enc["weights"] = torch.as_tensor(np.array(w), dtype=torch.float32)
        enc["msg_id"] = torch.as_tensor(np.array(m), dtype=torch.long)
        return enc

    g = torch.Generator().manual_seed(shuffle_seed)
    mk = lambda df, has_y, sh: DataLoader(_DS(df, has_y), batch_size=batch_size, shuffle=sh, generator=g if sh else None,
                                          collate_fn=collate, num_workers=num_workers)
    return mk(td.train, True, True), mk(td.val, True, False), mk(td.test, False, False)
