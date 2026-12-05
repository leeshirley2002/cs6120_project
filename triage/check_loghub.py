"""Check our parsing, masking and Drain against Loghub's hand-labelled 2k samples.

    python -m triage.check_loghub --root loghub-master/loghub-master

For each <System>_2k.log with its <System>_2k.log_structured.csv (LineId, Component, Level,
Content, EventId, ...), reports
  * header agreement: share of lines where our parser recovers the same message, component,
    level (and BGL alert label) as Loghub;
  * lines_in_split_true_templates: lines whose true template Drain spreads over several groups,
    the ones that could leak across a template-disjoint split (merges cannot leak);
  * grouping accuracy (Zhu et al., 2019): a line counts as correct when the set of lines in its
    predicted group is exactly the set in its true EventId group, for
      M7 exact       - identical masked messages form a group
      template group - the report's regex groups (digits collapsed)
      Drain on M7    - the templates used for the template-disjoint split
Writes <out>/check_loghub.json and a per-system CSV of the largest disagreements.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .drain import fit_templates
from .masking import mask_m7, template_group
from .prepare import LINE_PARSERS

SYSTEMS = {"bgl": "BGL", "hdfs": "HDFS", "openstack": "OpenStack"}


def grouping_accuracy(pred, gold) -> float:
    df = pd.DataFrame({"p": list(pred), "g": list(gold)})
    pg = df.groupby(["p", "g"]).size()
    ps = df.groupby("p").size()
    gs = df.groupby("g").size()
    ok = sum(n for (p, g), n in pg.items() if n == ps[p] == gs[g])
    return ok / len(df)


def check_system(corpus: str, folder: Path) -> tuple[dict, pd.DataFrame]:
    name = SYSTEMS[corpus]
    log_path = folder / f"{name}_2k.log"
    st = pd.read_csv(folder / f"{name}_2k.log_structured.csv", dtype=str, keep_default_na=False)
    with open(log_path, encoding="utf-8", errors="replace") as f:
        lines = [l.rstrip("\r\n") for l in f]
    parse = LINE_PARSERS[corpus]
    recs = {i: parse(l) for i, l in enumerate(lines, 1)}
    st["LineId"] = st["LineId"].astype(int)
    ours = st["LineId"].map(recs)
    kept = ours.notna()

    def agree(field, col, fn=lambda x: x):
        return float((ours[kept].map(lambda r: r[field]) == st.loc[kept, col].map(fn)).mean())

    res = {"system": name, "lines_in_csv": len(st), "lines_in_log": len(lines),
           "dropped_by_our_parser": int((~kept).sum()),
           "message_match": agree("message", "Content", str.strip),
           "component_match": agree("component", "Component"),
           "level_match": agree("level", "Level")}
    if corpus == "bgl":
        res["alert_match"] = agree("alert", "Label", lambda x: "normal" if x == "-" else x)

    content = st["Content"].str.strip()
    m7 = content.map(mask_m7)
    first = list(dict.fromkeys(m7))
    tid, templates = fit_templates(first)
    drain_of = dict(zip(first, tid))
    gold = st["EventId"]
    res.update({
        "true_templates": int(gold.nunique()),
        "m7_messages": int(m7.nunique()),
        "template_groups": int(m7.map(template_group).nunique()),
        "drain_templates": len(templates),
        "GA_m7_exact": grouping_accuracy(m7, gold),
        "GA_template_group": grouping_accuracy(m7.map(template_group), gold),
        "GA_drain_m7": grouping_accuracy(m7.map(drain_of), gold),
    })
    # leak risk for template-disjoint splits: lines whose true template is spread over
    # several Drain groups (could land on both sides). Merges are harmless there.
    d = pd.DataFrame({"g": gold, "p": m7.map(drain_of)})
    spread = d.groupby("g")["p"].nunique()
    res["lines_in_split_true_templates"] = int(d["g"].isin(spread[spread > 1].index).sum())
    # where Drain disagrees: true templates split over several Drain groups, or merged into one
    df = pd.DataFrame({"gold": gold, "true_template": st["EventTemplate"], "drain": m7.map(drain_of)})
    split = (df.groupby("gold").agg(true_template=("true_template", "first"), lines=("drain", "size"),
                                    drain_groups=("drain", "nunique"))
             .query("drain_groups > 1").assign(kind="true template split by Drain"))
    merged = df.groupby("drain").agg(lines=("gold", "size"), true_ids=("gold", "nunique"),
                                     true_template=("true_template", lambda s: " || ".join(sorted(set(s))[:3])))
    merged = merged.query("true_ids > 1").assign(kind="true templates merged by Drain")
    merged.index = [f"drain:{i}" for i in merged.index]
    errs = pd.concat([split, merged.rename(columns={"true_ids": "drain_groups"})])
    errs["drain_template"] = ""
    return res, errs.sort_values("lines", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="loghub repo folder (contains BGL/, HDFS/, ...)")
    ap.add_argument("--out", type=Path, default=Path("results/check_loghub"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    allres = []
    for corpus, name in SYSTEMS.items():
        folder = a.root / name
        if not (folder / f"{name}_2k.log_structured.csv").exists():
            print(f"{name}: no 2k sample under {folder}, skipped")
            continue
        res, errs = check_system(corpus, folder)
        allres.append(res)
        errs.to_csv(a.out / f"{corpus}_drain_disagreements.csv")
    df = pd.DataFrame(allres).set_index("system").T
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(df)
    (a.out / "check_loghub.json").write_text(json.dumps(allres, indent=2))


if __name__ == "__main__":
    sys.exit(main())
