"""Merge the support-ticket data (Tobi-Bueck/customer-support-tickets) into the main pipeline.

    python -m triage.tickets --input data/raw/tickets.csv      # CSV, JSON lines or Parquet

Keeps the English tickets (report: 16,338), text = subject + newline + body, labels
`priority` (3 levels) and `queue` (10 departments). Output has the same layout as a
log corpus (`data/processed/tickets/...`), so splits, loaders, baselines and the
evaluator work on it unchanged. Tickets have no timestamps: only random splits apply.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .prepare import Dropped, build_corpus


def read_any(path: Path) -> pd.DataFrame:
    s = "".join(path.suffixes).lower()
    if s.endswith(".parquet"):
        return pd.read_parquet(path)
    if s.endswith((".jsonl", ".json")):
        return pd.read_json(path, lines=s.endswith(".jsonl"))
    return pd.read_csv(path)


def prepare_tickets(path: Path, language: str | None = "en", subject_col="subject", body_col="body",
                    priority_col="priority", queue_col="queue", language_col="language", log=print):
    df = read_any(path)
    need = [body_col, priority_col, queue_col]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f"columns {miss} not in {path}; found {list(df.columns)} (use --*-col options)")
    if language and language_col in df.columns:
        df = df[df[language_col].astype(str).str.lower() == language]
    subj = df[subject_col].fillna("").astype(str) if subject_col in df.columns else ""
    text = (subj + "\n" + df[body_col].fillna("").astype(str)).str.strip()
    dropped = Dropped()
    recs = []
    for i, (t, p, q) in enumerate(zip(text, df[priority_col], df[queue_col])):
        if not t or pd.isna(p) or pd.isna(q):
            dropped.add(str(t))
            continue
        recs.append({"ts": i, "message": t, "priority": str(p).strip().lower(), "queue": str(q).strip()})
    return build_corpus(recs, "tickets", ["priority", "queue"], [], sort=False, dropped=dropped, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--language", default="en", help="keep this language only ('' keeps all)")
    for c in ("subject", "body", "priority", "queue", "language"):
        ap.add_argument(f"--{c}-col", default=c)
    a = ap.parse_args(argv)
    prepare_tickets(a.input, a.language or None, a.subject_col, a.body_col, a.priority_col,
                    a.queue_col, a.language_col)


if __name__ == "__main__":
    sys.exit(main())
