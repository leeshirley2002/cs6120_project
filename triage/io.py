"""Paths and table I/O shared by every module.

Layout (relative to $TRIAGE_DATA, default ./data):
  raw/                          Loghub files and the ticket CSV, as downloaded
  processed/<corpus>/events.*   one row per log line, in chronological order (row id = position)
  processed/<corpus>/messages_<view>.*   unique texts per view: id, text
  processed/<corpus>/templates.*         Drain template per id
  splits/<corpus>/<name>.npy    int8 per events row: 0 train, 1 val, 2 test, -1 unused
  splits/<corpus>/<name>.json   manifest (counts, seed, fingerprint of events table)
Tables are Parquet when pyarrow is installed, otherwise gzipped CSV.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN, VAL, TEST, UNUSED = 0, 1, 2, -1
SPLIT_NAMES = {TRAIN: "train", VAL: "val", TEST: "test"}

# task name -> label column, per corpus
TASKS = {
    "bgl": {"component": "component", "severity": "level", "alert": "alert"},
    "hdfs": {"component": "component", "severity": "level"},
    "openstack": {"component": "component", "severity": "level"},
    "tickets": {"priority": "priority", "queue": "queue"},
}
CORPORA = tuple(TASKS)


def data_root() -> Path:
    return Path(os.environ.get("TRIAGE_DATA", "data"))


def processed_dir(corpus: str) -> Path:
    return data_root() / "processed" / corpus


def splits_dir(corpus: str) -> Path:
    return data_root() / "splits" / corpus


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df: pd.DataFrame, path_no_ext: Path) -> Path:
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    if _has_parquet():
        p = path_no_ext.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = path_no_ext.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
    return p


def load_table(path_no_ext: Path, columns=None) -> pd.DataFrame:
    pq = path_no_ext.with_suffix(".parquet")
    if pq.exists():
        return pd.read_parquet(pq, columns=columns)
    gz = path_no_ext.with_suffix(".csv.gz")
    if gz.exists():
        return pd.read_csv(gz, keep_default_na=False, na_values=[], usecols=columns,
                           dtype={"text": str})
    raise FileNotFoundError(f"{pq} or {gz} not found; run `python -m triage.prepare` first")


def load_events(corpus: str, columns=None) -> pd.DataFrame:
    return load_table(processed_dir(corpus) / "events", columns=columns)


def load_messages(corpus: str, view: str) -> pd.Series:
    """Series indexed by message id -> text."""
    df = load_table(processed_dir(corpus) / f"messages_{view}")
    return pd.Series(df["text"].astype(str).values, index=df["id"].values)


def fingerprint(events: pd.DataFrame) -> str:
    """Cheap identity of an events table, stored in split manifests to catch mismatches."""
    h = hashlib.sha1()
    h.update(str(len(events)).encode())
    if "m7_id" in events:
        h.update(np.ascontiguousarray(events["m7_id"].to_numpy(np.int64)).tobytes())
    return h.hexdigest()[:16]


def save_split(corpus: str, name: str, assign: np.ndarray, manifest: dict) -> Path:
    d = splits_dir(corpus)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{name}.npy", assign.astype(np.int8))
    with open(d / f"{name}.json", "w") as f:
        json.dump(manifest, f, indent=2, default=_json_default)
    return d / f"{name}.npy"


def load_split(corpus: str, name: str, events: pd.DataFrame | None = None) -> np.ndarray:
    d = splits_dir(corpus)
    assign = np.load(d / f"{name}.npy")
    if events is not None:
        if len(assign) != len(events):
            raise ValueError(f"split {name} has {len(assign)} rows, events has {len(events)}")
        man = json.loads((d / f"{name}.json").read_text())
        fp = man.get("events_fingerprint")
        if fp and "m7_id" in events and fp != fingerprint(events):
            raise ValueError(f"split {name} was built from a different events table; rebuild splits")
    return assign


def list_splits(corpus: str) -> list[str]:
    d = splits_dir(corpus)
    return sorted(p.stem for p in d.glob("*.npy")) if d.exists() else []


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
