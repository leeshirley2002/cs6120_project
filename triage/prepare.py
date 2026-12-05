"""Parse Loghub logs into the shared events table (preliminary report, Appendix B).

    python -m triage.prepare --corpus bgl            # or hdfs, openstack, all
    python -m triage.prepare --corpus bgl --max-lines 200000   # quick look

Expects the Loghub files somewhere under data/raw/ (searched recursively):
    BGL.log | HDFS.log (+ anomaly_label.csv) | openstack_normal1.log, openstack_normal2.log,
    openstack_abnormal.log
Writes data/processed/<corpus>/{events, messages_raw, messages_m5, messages_m7, templates}
plus stats.json. Rows of `events` are in chronological order, so a row's index is
its position in time and every split file is aligned to it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from array import array
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from .drain import fit_templates
from .io import CORPORA, data_root, processed_dir, save_table
from .masking import m7_from_m5, mask_m5, template_group

# ----------------------------------------------------------------------------- parsers
BGL_LEVELS = {"INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"}
HDFS_LEVELS = {"INFO", "WARN", "ERROR", "FATAL", "DEBUG"}
OPENSTACK_LEVELS = {"INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG"}
_UPPER = re.compile(r"^[A-Z_]+$")
_HDFS = re.compile(r"^(\d{6}) (\d{6}) (\d+) (\w+) ([\w.$]+): ?(.*)$")
_OPENSTACK = re.compile(
    r"^(\S+) (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}(?:\.\d+)?) (\d+) (\w+) (\S+) (?:(\[[^\]]*\]) ?)?(.*)$")
# the [request context] is optional: traceback lines have none (the report keeps them, 207,812 lines)
_BLK = re.compile(r"blk_-?\d+")


class Dropped:
    def __init__(self):
        self.n = 0
        self.examples: list[str] = []

    def add(self, line: str):
        self.n += 1
        if len(self.examples) < 5:
            self.examples.append(line[:200])


def _lines(paths: Iterable[Path], max_lines: int | None) -> Iterator[str]:
    n = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line.rstrip("\r\n")
                n += 1
                if max_lines and n >= max_lines:
                    return


def bgl_line(line: str) -> dict | None:
    # alert tag, epoch, date, node, time, node, type, component, level, message
    f = line.split(" ", 9)
    if len(f) < 10 or not f[9].strip() or f[8] not in BGL_LEVELS or not _UPPER.match(f[7]):
        return None
    return {"ts": f[4], "message": f[9].strip(), "component": f[7], "level": f[8],
            "alert": "normal" if f[0] == "-" else f[0]}


def hdfs_line(line: str) -> dict | None:
    # date, time, pid, level, component, message
    m = _HDFS.match(line)
    if not m or not m.group(6).strip() or m.group(4) not in HDFS_LEVELS:
        return None
    msg = m.group(6).strip()
    return {"ts": m.group(1) + m.group(2), "message": msg, "component": m.group(5),
            "level": m.group(4), "blocks": " ".join(dict.fromkeys(_BLK.findall(msg)))}


def openstack_line(line: str) -> dict | None:
    # log file, date, time, pid, level, component, [request context], message
    m = _OPENSTACK.match(line)
    if not m or not m.group(8).strip() or m.group(5) not in OPENSTACK_LEVELS:
        return None
    return {"ts": f"{m.group(2)} {m.group(3)}", "message": m.group(8).strip(),
            "component": m.group(6), "level": m.group(5),
            "source_file": Path(m.group(1)).name.split(".log")[0]}


def _parse(line_fn, paths, dropped: Dropped, max_lines=None):
    for line in _lines(paths, max_lines):
        rec = line_fn(line)
        if rec is None:
            dropped.add(line)
        else:
            yield rec


def parse_bgl(paths, dropped, max_lines=None):
    return _parse(bgl_line, paths, dropped, max_lines)


def parse_hdfs(paths, dropped, max_lines=None):
    return _parse(hdfs_line, paths, dropped, max_lines)


def parse_openstack(paths, dropped, max_lines=None):
    return _parse(openstack_line, paths, dropped, max_lines)


LINE_PARSERS = {"bgl": bgl_line, "hdfs": hdfs_line, "openstack": openstack_line}


SPECS = {
    "bgl": dict(files=["BGL.log"], sample=["BGL_2k.log"], parser=parse_bgl,
                labels=["component", "level", "alert"], extras=[], sort=False),
    "hdfs": dict(files=["HDFS.log"], sample=["HDFS_2k.log"], parser=parse_hdfs,
                 labels=["component", "level"], extras=["blocks"], sort=False),
    "openstack": dict(files=["openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log"],
                      sample=["OpenStack_2k.log"], parser=parse_openstack, labels=["component", "level"],
                      extras=["source_file"], sort=True),  # three files interleave in time
}


def find_raw(name: str, root: Path | None = None) -> Path:
    root = root or data_root() / "raw"
    hits = [p for p in root.rglob("*") if p.is_file() and p.name.lower() == name.lower()]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return sorted(hits, key=lambda p: len(str(p)))[0]


# ----------------------------------------------------------------------------- builder
def build_corpus(records: Iterable[dict], corpus: str, labels: list[str], extras: list[str],
                 sort: bool, dropped: Dropped | None = None, log=print) -> dict:
    """Turn parsed records into the events/messages/templates tables and write them."""
    t0 = time.time()
    raw_ids: dict[str, int] = {}
    m5_ids: dict[str, int] = {}
    m7_ids: dict[str, int] = {}
    m5_of_raw = array("q")
    m7_of_m5 = array("q")
    raw_col = array("q")
    # every per-line column is dictionary-encoded (value -> code, plus an int32 array of codes):
    # one Python string per line and column needed >6 GB on HDFS's 11.2M lines
    col_names = ["ts", *labels, *extras]
    col_vocab: dict[str, dict] = {c: {} for c in col_names}
    col_codes: dict[str, array] = {c: array("i") for c in col_names}

    for i, rec in enumerate(records):
        text = rec["message"]
        rid = raw_ids.get(text)
        if rid is None:
            rid = raw_ids[text] = len(raw_ids)
            m5 = mask_m5(text)
            i5 = m5_ids.get(m5)
            if i5 is None:
                i5 = m5_ids[m5] = len(m5_ids)
                m7 = m7_from_m5(m5)
                i7 = m7_ids.get(m7)
                if i7 is None:
                    i7 = m7_ids[m7] = len(m7_ids)
                m7_of_m5.append(i7)
            m5_of_raw.append(i5)
        raw_col.append(rid)
        for c in col_names:
            v = rec.get(c, "")
            voc = col_vocab[c]
            code = voc.get(v)
            if code is None:
                code = voc[v] = len(voc)
            col_codes[c].append(code)
        if (i + 1) % 1_000_000 == 0:
            log(f"  {i + 1:,} lines  ({len(raw_ids):,} raw / {len(m5_ids):,} m5 / {len(m7_ids):,} m7 unique)"
                f"  {time.time() - t0:.0f}s")

    n = len(raw_col)
    if n == 0:
        raise ValueError(f"no lines parsed for {corpus}")
    raw_id = np.frombuffer(raw_col, dtype=np.int64)
    m5_id = np.frombuffer(m5_of_raw, dtype=np.int64)[raw_id]
    m7_id = np.frombuffer(m7_of_m5, dtype=np.int64)[m5_id]

    ev_cols = {}
    for c in col_names:
        codes = np.frombuffer(col_codes[c], dtype=np.int32)
        values = np.empty(len(col_vocab[c]), dtype=object)
        values[:] = list(col_vocab[c])
        if c in labels or c == "source_file":
            order = np.argsort(values.astype(str), kind="stable")   # sorted categories, as pd.Categorical(v)
            remap = np.empty(len(order), dtype=np.int32)
            remap[order] = np.arange(len(order), dtype=np.int32)
            ev_cols[c] = pd.Categorical.from_codes(remap[codes], categories=values[order])
        else:
            ev_cols[c] = values[codes]
        del col_codes[c], col_vocab[c]
    ev = pd.DataFrame(ev_cols)
    del ev_cols
    ev["raw_id"], ev["m5_id"], ev["m7_id"] = raw_id, m5_id, m7_id
    if sort:
        ev = ev.iloc[np.argsort(ev["ts"].to_numpy(), kind="stable")].reset_index(drop=True)

    # Drain over unique M7 messages, in order of first occurrence in time
    m7_texts = list(m7_ids)
    uniq, first = np.unique(ev["m7_id"].to_numpy(), return_index=True)
    order = uniq[np.argsort(first)]
    tmpl_seq, tmpl_strings = fit_templates([m7_texts[i] for i in order])
    tmpl_of_m7 = np.empty(len(m7_texts), dtype=np.int64)
    tmpl_of_m7[order] = tmpl_seq
    groups: dict[str, int] = {}
    group_of_m7 = np.array([groups.setdefault(template_group(t), len(groups)) for t in m7_texts])
    ev["tmpl_id"] = tmpl_of_m7[ev["m7_id"].to_numpy()]
    ev["group_id"] = group_of_m7[ev["m7_id"].to_numpy()]

    out = processed_dir(corpus)
    save_table(ev, out / "events")
    for view, d in (("raw", raw_ids), ("m5", m5_ids), ("m7", m7_ids)):
        save_table(pd.DataFrame({"id": np.arange(len(d)), "text": list(d)}), out / f"messages_{view}")
    lines_per_tmpl = np.bincount(ev["tmpl_id"].to_numpy(), minlength=len(tmpl_strings))
    save_table(pd.DataFrame({"id": np.arange(len(tmpl_strings)), "template": tmpl_strings,
                             "n_lines": lines_per_tmpl}), out / "templates")

    top10 = np.sort(lines_per_tmpl)[::-1][:10].sum() / n
    stats = {
        "corpus": corpus, "lines": n, "dropped": dropped.n if dropped else 0,
        "dropped_examples": dropped.examples if dropped else [],
        "unique_raw": len(raw_ids), "unique_m5": len(m5_ids), "unique_m7": len(m7_ids),
        "drain_templates": len(tmpl_strings), "template_groups": len(groups),
        "top10_template_share": round(float(top10), 4),
        "classes": {c: ev[c].value_counts().to_dict() for c in labels},
        "seconds": round(time.time() - t0, 1),
    }
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=int)
    log(f"{corpus}: {n:,} lines, {stats['dropped']:,} dropped, {len(m7_ids):,} M7 messages, "
        f"{len(tmpl_strings):,} Drain templates, {len(groups):,} template groups "
        f"-> {out}  ({stats['seconds']}s)")
    return stats


def prepare(corpus: str, raw_root: Path | None = None, max_lines: int | None = None, log=print,
            sample: bool = False) -> dict:
    """sample=True reads Loghub's 2,000-line samples (<Name>_2k.log, as in the GitHub repo)."""
    spec = SPECS[corpus]
    paths = [find_raw(f, raw_root) for f in spec["sample" if sample else "files"]]
    log(f"{corpus}: reading {', '.join(str(p) for p in paths)}")
    dropped = Dropped()
    recs = spec["parser"](paths, dropped, max_lines)
    stats = build_corpus(recs, corpus, spec["labels"], spec["extras"], spec["sort"], dropped, log)
    if corpus == "hdfs" and sample:
        log("hdfs_sessions: skipped (the 2k sample has no anomaly_label.csv)")
    elif corpus == "hdfs":
        from .sessions import build_hdfs_sessions
        build_hdfs_sessions(find_raw("anomaly_label.csv", raw_root), log=log)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, choices=[c for c in CORPORA if c != "tickets"] + ["all"])
    ap.add_argument("--raw", type=Path, default=None, help="folder with Loghub files (default data/raw)")
    ap.add_argument("--max-lines", type=int, default=None, help="parse only the first N lines")
    ap.add_argument("--sample", action="store_true",
                    help="use Loghub's 2k-line samples (BGL_2k.log ...) from the GitHub repo; "
                         "set TRIAGE_DATA to a separate folder so they never mix with the full data")
    a = ap.parse_args(argv)
    for c in (["bgl", "hdfs", "openstack"] if a.corpus == "all" else [a.corpus]):
        prepare(c, a.raw, a.max_lines, sample=a.sample)


if __name__ == "__main__":
    sys.exit(main())
