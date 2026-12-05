"""Frozen split files shared by the whole team.

    python -m triage.splits --corpus bgl                  # R (seeds 0-4), C, T (seeds 0-4)
    python -m triage.splits --corpus tickets --protocols R --seeds 0 1 2 3 42
    python -m triage.splits --corpus bgl --list           # show existing splits

Protocols (70/15/15):
  R  random, stratified on the joint label of all tasks; strata with < 4 lines stay in train
  C  chronological: first 70% of rows train, next 15% val, last 15% test (no seed)
  T  template-disjoint: whole Drain templates are held out. Templates are stratified on
     the majority label of `--stratify` (default: the corpus's fine task) and assigned
     70/15/15 by template count; strata with < 3 templates stay in train, and so do the
     high-volume templates (> --max-heldout-share of all lines, default 2%).

Each split is data/splits/<corpus>/<NAME>.npy (int8 per events row: 0/1/2) plus a JSON
manifest. Names: R_s<seed>, C, T_s<seed>. Never regenerate a split someone has already
reported results on; add new seeds instead.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .io import (SPLIT_NAMES, TASKS, TEST, TRAIN, VAL, fingerprint, list_splits, load_events,
                 load_split, save_split)
from . import sessions  # noqa: F401  (registers hdfs_sessions tasks)

FRACS = (0.70, 0.15, 0.15)
DEFAULT_STRATIFY = {"bgl": "alert", "hdfs": "level", "openstack": "level", "tickets": "queue",
                    "hdfs_sessions": "anomaly"}


def _assign_by_fraction(frac: np.ndarray) -> np.ndarray:
    out = np.full(len(frac), TEST, dtype=np.int8)
    out[frac < FRACS[0] + FRACS[1]] = VAL
    out[frac < FRACS[0]] = TRAIN
    return out


def random_split(labels: pd.DataFrame, seed: int, min_stratum: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    key = pd.Series(labels.astype(str).groupby(list(labels.columns), sort=False).ngroup().to_numpy())
    u = pd.Series(rng.random(len(key)))
    size = key.map(key.value_counts())
    # position of each row within its stratum after a random shuffle, as a fraction
    rank = u.groupby(key).rank(method="first") - 1
    frac = (rank / size).to_numpy()
    out = _assign_by_fraction(frac)
    out[(size < min_stratum).to_numpy()] = TRAIN
    return out


def chronological_split(n: int) -> np.ndarray:
    out = np.full(n, TEST, dtype=np.int8)
    a, b = int(round(n * FRACS[0])), int(round(n * (FRACS[0] + FRACS[1])))
    out[:a], out[a:b] = TRAIN, VAL
    return out


def template_disjoint_split(groups: np.ndarray, strat: pd.Series, seed: int, min_templates: int = 3,
                            max_heldout_share: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Returns (assignment per row, assignment per template id).

    Templates holding more than `max_heldout_share` of all lines always stay in train:
    a handful of routine templates carry most of the volume, and letting one of them
    fall into val/test makes line counts swing by an order of magnitude between seeds."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": groups, "y": strat.astype(str).to_numpy()})
    maj = df.groupby("g")["y"].agg(lambda s: s.value_counts().index[0])
    share = df["g"].value_counts(normalize=True)
    maj = maj[share.reindex(maj.index).to_numpy() <= max_heldout_share]
    n_t = int(groups.max()) + 1
    t_assign = np.full(n_t, TRAIN, dtype=np.int8)
    for _, tids in maj.groupby(maj):
        ids = tids.index.to_numpy()
        if len(ids) < min_templates:
            continue
        ids = ids[rng.permutation(len(ids))]
        k = len(ids)
        n_val = max(1, int(round(k * FRACS[1])))
        n_test = max(1, int(round(k * FRACS[2])))
        n_train = k - n_val - n_test
        if n_train < 1:
            continue
        t_assign[ids[n_train:n_train + n_val]] = VAL
        t_assign[ids[n_train + n_val:]] = TEST
    return t_assign[groups], t_assign


def _summary(ev: pd.DataFrame, assign: np.ndarray, corpus: str) -> dict:
    s = {"lines": {SPLIT_NAMES[k]: int((assign == k).sum()) for k in SPLIT_NAMES},
         "m7_messages": {SPLIT_NAMES[k]: int(ev.loc[assign == k, "m7_id"].nunique()) for k in SPLIT_NAMES},
         "templates": {SPLIT_NAMES[k]: int(ev.loc[assign == k, "tmpl_id"].nunique()) for k in SPLIT_NAMES}}
    train_msgs = set(ev.loc[assign == TRAIN, "m7_id"].unique())
    test = assign == TEST
    s["test_lines_seen_in_train"] = float(ev.loc[test, "m7_id"].isin(train_msgs).mean()) if test.any() else None
    novel = {}
    for task, col in TASKS[corpus].items():
        tr = set(ev.loc[assign == TRAIN, col].astype(str).unique())
        te = ev.loc[test, col].astype(str)
        cls = sorted(set(te.unique()) - tr)
        novel[task] = {"test_classes": int(te.nunique()), "novel_classes": cls,
                       "novel_line_share": float(te.isin(cls).mean()) if len(te) else 0.0}
    s["novel_classes"] = novel
    return s


def build_splits(corpus: str, protocols=("R", "C", "T"), seeds=(0, 1, 2, 3, 4),
                 stratify: str | None = None, overwrite: bool = False, max_heldout_share: float = 0.02,
                 log=print) -> list[str]:
    label_cols = list(TASKS[corpus].values())
    ev = load_events(corpus, columns=list(dict.fromkeys(label_cols + ["m7_id", "tmpl_id"])))
    fp = fingerprint(ev)
    existing = set(list_splits(corpus))
    made = []
    strat_task = stratify or DEFAULT_STRATIFY[corpus]
    strat_col = TASKS[corpus].get(strat_task, strat_task)

    def emit(name, assign, extra):
        if not (assign == TEST).any() or not (assign == VAL).any():
            log(f"  {corpus}/{name}: empty val or test set (too few templates below "
                f"--max-heldout-share), skipped")
            return
        if name in existing and not overwrite:
            log(f"  {corpus}/{name}: exists, kept (use --overwrite to rebuild)")
            return
        man = {"corpus": corpus, "name": name, "fractions": FRACS, "events_fingerprint": fp,
               "n_rows": len(ev), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               **extra, **_summary(ev, assign, corpus)}
        save_split(corpus, name, assign, man)
        made.append(name)
        log(f"  {corpus}/{name}: train/val/test lines {man['lines']['train']:,}/{man['lines']['val']:,}/"
            f"{man['lines']['test']:,}; test lines seen in train {man['test_lines_seen_in_train']:.1%}")

    for p in protocols:
        if p == "C":
            if corpus == "tickets":
                log("  tickets: no timestamps, skipping C")
                continue
            emit("C", chronological_split(len(ev)), {"protocol": "C"})
        elif p == "R":
            for s in seeds:
                emit(f"R_s{s}", random_split(ev[label_cols], s), {"protocol": "R", "seed": s})
        elif p == "T":
            if corpus in ("tickets", "hdfs_sessions"):
                log(f"  {corpus}: every text is its own template, skipping T")
                continue
            for s in seeds:
                a, t_assign = template_disjoint_split(ev["tmpl_id"].to_numpy(), ev[strat_col], s,
                                                     max_heldout_share=max_heldout_share)
                emit(f"T_s{s}", a, {"protocol": "T", "seed": s, "stratify": strat_task,
                                    "max_heldout_share": max_heldout_share,
                                    "template_assignment": t_assign})
        else:
            raise ValueError(f"unknown protocol {p}")
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--protocols", nargs="+", default=["R", "C", "T"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--stratify", default=None, help="task whose majority label stratifies T")
    ap.add_argument("--max-heldout-share", type=float, default=0.02)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for n in list_splits(a.corpus):
            a_ = load_split(a.corpus, n)
            print(n, {SPLIT_NAMES[k]: int((a_ == k).sum()) for k in SPLIT_NAMES})
        return
    build_splits(a.corpus, a.protocols, a.seeds, a.stratify, a.overwrite, a.max_heldout_share)


if __name__ == "__main__":
    sys.exit(main())
