"""HDFS block sessions (sanity-check task) in the same table layout as a log corpus.

Corpus name `hdfs_sessions`: one row per block, ordered by the first line that mentions
it (so protocol C works unchanged). The session's "message" is its sequence of M7
message ids, e.g. "E5 E5 E22 E11", the event-key sequence of He et al. (2016); a
row's m7_id is the id of that unique sequence, so seen/unseen analysis also works.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .io import TASKS, load_events, processed_dir, save_table

TASKS.setdefault("hdfs_sessions", {"anomaly": "anomaly"})


def build_hdfs_sessions(label_csv: Path, log=print) -> pd.DataFrame:
    ev = load_events("hdfs", columns=["blocks", "m7_id"])
    blocks = ev["blocks"].astype(str)
    has = blocks != ""
    ex = pd.DataFrame({"row": np.flatnonzero(has.to_numpy()), "blocks": blocks[has].str.split(" ").values,
                       "m7": ev["m7_id"].to_numpy()[has.to_numpy()]}).explode("blocks")
    ex = ex[ex["blocks"] != ""]
    g = ex.groupby("blocks", sort=False)
    seq = g["m7"].apply(lambda s: " ".join(f"E{x}" for x in s))
    first = g["row"].min()

    lab = pd.read_csv(label_csv)
    lab.columns = [c.strip() for c in lab.columns]
    lab_map = dict(zip(lab["BlockId"].astype(str), lab["Label"].astype(str).str.strip()))
    s = pd.DataFrame({"block_id": seq.index, "seq": seq.values, "first_row": first.loc[seq.index].values})
    s["anomaly"] = s["block_id"].map(lab_map)
    missing = s["anomaly"].isna().sum()
    s = s.dropna(subset=["anomaly"])
    s["anomaly"] = s["anomaly"].str.lower().map({"anomaly": "anomaly", "normal": "normal"}).fillna(s["anomaly"])
    s = s.sort_values("first_row", kind="stable").reset_index(drop=True)

    seq_ids: dict[str, int] = {}
    s["m7_id"] = [seq_ids.setdefault(x, len(seq_ids)) for x in s["seq"]]
    s["raw_id"] = s["m5_id"] = s["tmpl_id"] = s["group_id"] = s["m7_id"]
    s["ts"] = s["first_row"]
    out = processed_dir("hdfs_sessions")
    save_table(s.drop(columns=["seq"]), out / "events")
    msgs = pd.DataFrame({"id": np.arange(len(seq_ids)), "text": list(seq_ids)})
    for view in ("raw", "m5", "m7"):
        save_table(msgs, out / f"messages_{view}")
    log(f"hdfs_sessions: {len(s):,} blocks ({(s['anomaly'] == 'anomaly').mean():.1%} anomalous), "
        f"{len(seq_ids):,} unique sequences; {missing} blocks without a label dropped")
    return s
