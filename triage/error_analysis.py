"""Error analysis of unseen templates under drift (BGL, chronological split C, M7 view).

    python -m triage.error_analysis --corpus bgl --split C

Which test templates do the models get wrong, how concentrated are the errors, and what
happens to the classes whose frequency shifts between the training and test periods
(component MONITOR, severity FAILURE) or that are new in the test period (alert types)?

Uses the prediction files of the linear baselines (re-created here if missing) and of the
TextCNN runs (train seed 0). Writes
  results/error_analysis/<corpus>_<split>_templates.csv   per test template x model accuracy
  results/error_analysis/<corpus>_<split>_top_errors.csv  templates ranked by wrong lines
  results/error_analysis/<corpus>_<split>_classes.csv     class counts train/test + recall per model
  results/error_analysis/<corpus>_<split>_summary.json    headline numbers
  results/error_analysis.md                              readable summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import read_predictions
from .io import TASKS, TEST, TRAIN, load_events, load_split, load_table, processed_dir

MODELS = [("word-svm", "ce"), ("char-svm", "ce"), ("textcnn-w2v", "ce"), ("textcnn-ft", "ce"),
          ("textcnn-ft", "cw"), ("textcnn-ft", "focal2"), ("bert-base", "ce"), ("bert-base", "cw")]
SHIFT = {"component": ["MONITOR"], "severity": ["FAILURE"]}


def pred_path(preds_dir: Path, corpus, task, split, model, loss, view="m7") -> Path:
    d = preds_dir / corpus / task / split
    if model.startswith("textcnn") or model.endswith(("softmax", "-base")):  # files carry loss + seed
        return d / f"{model}_{view}_{loss}_s0.csv.gz"
    return d / f"{model}_{view}.csv.gz"


def ensure_baseline(preds_dir, corpus, task, split, model, view="m7"):
    p = pred_path(preds_dir, corpus, task, split, model, "ce", view)
    if not p.exists() and not model.startswith("textcnn") and not model.endswith(("softmax", "-base")):
        from .baselines import run_one
        from .data import load_task
        feats, clf = model.split("-")
        run_one(load_task(corpus, task, view, split), feats, clf, False, None, preds_dir,
                latency=False, log=lambda *a: None)
    return p


def short(s: str, n: int = 70) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n - 1] + "…"


def analyse(corpus: str = "bgl", split: str = "C", preds_dir: Path = Path("preds"),
            out_dir: Path = Path("results/error_analysis"), models=MODELS, md_path=Path("results/error_analysis.md")):
    tasks = list(TASKS[corpus])
    label_cols = [TASKS[corpus][t] for t in tasks]
    ev = load_events(corpus, columns=list(dict.fromkeys(label_cols + ["m7_id", "tmpl_id"])))
    assign = load_split(corpus, split, ev)
    tr, te = assign == TRAIN, np.flatnonzero(assign == TEST)
    tmpl_text = load_table(processed_dir(corpus) / "templates").set_index("id")["template"]
    T = pd.DataFrame({"tmpl_id": ev["tmpl_id"].to_numpy()[te], "m7_id": ev["m7_id"].to_numpy()[te]})
    T["seen_tmpl"] = np.isin(T["tmpl_id"], np.unique(ev["tmpl_id"].to_numpy()[tr]))
    T["seen_msg"] = np.isin(T["m7_id"], np.unique(ev["m7_id"].to_numpy()[tr]))

    avail = []
    for task, col in zip(tasks, label_cols):
        T[f"gold:{task}"] = ev[col].astype(str).to_numpy()[te]
        for model, loss in models:
            p = ensure_baseline(preds_dir, corpus, task, split, model)
            p = pred_path(preds_dir, corpus, task, split, model, loss)
            if not p.exists():
                continue
            pr = read_predictions(p).drop_duplicates("msg_id").set_index("msg_id")["pred"].astype(str)
            name = model if loss == "ce" else f"{model}+{loss}"
            T[f"pred:{task}:{name}"] = pr.reindex(T["m7_id"]).to_numpy()
            avail.append((task, name))
    names = list(dict.fromkeys(n for _, n in avail))

    # ---- per template
    rows = []
    for tid, g in T.groupby("tmpl_id", sort=False):
        r = {"tmpl_id": tid, "template": tmpl_text.get(tid, ""), "seen_in_train": bool(g["seen_tmpl"].iloc[0]),
             "n_test_lines": len(g), "n_messages": g["m7_id"].nunique()}
        for task in tasks:
            vc = g[f"gold:{task}"].value_counts()
            r[f"{task}:gold"], r[f"{task}:purity"] = vc.index[0], vc.iloc[0] / len(g)
            for t2, n in avail:
                if t2 == task:
                    r[f"{task}:acc:{n}"] = float((g[f"pred:{task}:{n}"] == g[f"gold:{task}"]).mean())
        rows.append(r)
    tmpl = pd.DataFrame(rows).sort_values("n_test_lines", ascending=False)

    # ---- top error templates
    top, conc = [], []
    for task, n in avail:
        wrong = T[f"pred:{task}:{n}"] != T[f"gold:{task}"]
        tot = int(wrong.sum())
        by = T[wrong].groupby("tmpl_id").size().sort_values(ascending=False)
        unseen_share = float((wrong & ~T["seen_tmpl"]).sum() / max(tot, 1))
        conc.append({"task": task, "model": n, "test_lines": len(T), "wrong_lines": tot,
                     "error_rate": tot / len(T), "errors_in_unseen_templates": unseen_share,
                     "errors_top1_template": float(by.iloc[:1].sum() / max(tot, 1)),
                     "errors_top3_templates": float(by.iloc[:3].sum() / max(tot, 1)),
                     "templates_with_errors": int(len(by))})
        for rank, (tid, k) in enumerate(by.iloc[:10].items(), start=1):
            g = T[(T.tmpl_id == tid)]
            gw = g[g[f"pred:{task}:{n}"] != g[f"gold:{task}"]]
            top.append({"task": task, "model": n, "rank": rank, "tmpl_id": tid, "template": tmpl_text.get(tid, ""),
                        "seen_in_train": bool(g["seen_tmpl"].iloc[0]), "n_test_lines": len(g), "wrong_lines": int(k),
                        "share_of_errors": k / max(tot, 1), "gold": gw[f"gold:{task}"].mode().iloc[0],
                        "predicted_as": gw[f"pred:{task}:{n}"].mode().iloc[0]})
    top = pd.DataFrame(top)
    conc = pd.DataFrame(conc)

    # ---- class shift and novel classes
    cls = []
    for task, col in zip(tasks, label_cols):
        gtr = ev[col].astype(str).to_numpy()[tr]
        n_tr = pd.Series(gtr).value_counts()
        m_tr = pd.DataFrame({"y": gtr, "m": ev["m7_id"].to_numpy()[tr]}).drop_duplicates().groupby("y").size()
        gte = T[f"gold:{task}"]
        for c, k in gte.value_counts().items():
            r = {"task": task, "class": c, "train_lines": int(n_tr.get(c, 0)), "train_messages": int(m_tr.get(c, 0)),
                 "test_lines": int(k), "test_messages": int(T.loc[gte == c, "m7_id"].nunique()),
                 "test_lines_unseen_tmpl": int(((gte == c) & ~T["seen_tmpl"]).sum())}
            for t2, n in avail:
                if t2 == task:
                    p = T.loc[gte == c, f"pred:{task}:{n}"]
                    r[f"recall:{n}"] = float((p == c).mean())
                    r[f"predicted_as:{n}"] = ", ".join(f"{a} {b / len(p):.0%}" for a, b in p.value_counts().iloc[:3].items())
            cls.append(r)
    cls = pd.DataFrame(cls)
    novel_pred = {}
    if "alert" in tasks:
        known = set(ev[TASKS[corpus]["alert"]].astype(str).to_numpy()[tr])
        novel = ~T["gold:alert"].isin(known)
        for t2, n in avail:
            if t2 == "alert" and novel.any():
                vc = T.loc[novel, f"pred:alert:{n}"].value_counts(normalize=True).iloc[:3]
                novel_pred[n] = {str(k): float(v) for k, v in vc.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{corpus}_{split}"
    tmpl.to_csv(out_dir / f"{stem}_templates.csv", index=False, float_format="%.4f")
    top.to_csv(out_dir / f"{stem}_top_errors.csv", index=False, float_format="%.4f")
    cls.to_csv(out_dir / f"{stem}_classes.csv", index=False, float_format="%.4f")
    summary = {"corpus": corpus, "split": split, "test_lines": int(len(T)),
               "test_templates": int(T.tmpl_id.nunique()),
               "unseen_templates": int(T.loc[~T.seen_tmpl, "tmpl_id"].nunique()),
               "lines_in_unseen_templates": float((~T.seen_tmpl).mean()),
               "lines_with_unseen_message": float((~T.seen_msg).mean()),
               "concentration": conc.to_dict("records"), "novel_predicted_as": novel_pred}
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_markdown(md_path, summary, conc, top, cls, tasks, names)
    return summary


def write_markdown(path: Path, s, conc, top, cls, tasks, names):
    L = [f"# Error analysis: {s['corpus'].upper()}, split {s['split']}, M7 view",
         "", "Generated by `python -m triage.error_analysis`; TextCNN rows are train seed 0.", "",
         f"{s['test_lines']:,} test lines in {s['test_templates']} Drain templates; {s['unseen_templates']} templates "
         f"({s['lines_in_unseen_templates']:.1%} of test lines) never occur in training, and "
         f"{s['lines_with_unseen_message']:.1%} of test lines carry an M7 message unseen in training.", "",
         "## How concentrated are the errors?", "",
         "| task | model | error rate | errors in unseen templates | top-1 template | top-3 templates | templates with errors |",
         "|---|---|---|---|---|---|---|"]
    for r in conc.itertuples():
        L.append(f"| {r.task} | {r.model} | {r.error_rate:.1%} | {r.errors_in_unseen_templates:.1%} | "
                 f"{r.errors_top1_template:.1%} | {r.errors_top3_templates:.1%} | {r.templates_with_errors} |")
    for task in tasks:
        L += ["", f"## Templates that fail most: {task}", "",
              "| model | rank | template | seen | test lines | wrong | share of errors | gold → predicted |",
              "|---|---|---|---|---|---|---|---|"]
        sub = top[(top.task == task) & (top["rank"] <= 3)]
        for r in sub.itertuples():
            L.append(f"| {r.model} | {r.rank} | `{short(r.template, 60)}` | {'yes' if r.seen_in_train else 'no'} | "
                     f"{r.n_test_lines:,} | {r.wrong_lines:,} | {r.share_of_errors:.1%} | {r.gold} → {r.predicted_as} |")
    L += ["", "## Classes whose frequency shifts (C): MONITOR and FAILURE", "",
          "| task | class | train lines | train msgs | test lines | test msgs | test lines in unseen templates |"
          + "".join(f" recall {n} |" for n in names), "|---|---|---|---|---|---|---|" + "---|" * len(names)]
    for task, cl in SHIFT.items():
        for c in cl:
            r = cls[(cls.task == task) & (cls["class"] == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            L.append(f"| {task} | {c} | {r.train_lines:,} | {r.train_messages:,} | {r.test_lines:,} | {r.test_messages:,} | "
                     f"{r.test_lines_unseen_tmpl:,} |" + "".join(
                         f" {r.get(f'recall:{n}', np.nan):.1%} |" if pd.notna(r.get(f"recall:{n}", np.nan)) else " – |"
                         for n in names))
    L += ["", "What the shifted classes are predicted as:", ""]
    for task, cl in SHIFT.items():
        for c in cl:
            r = cls[(cls.task == task) & (cls["class"] == c)]
            if r.empty:
                continue
            for n in names:
                v = r.iloc[0].get(f"predicted_as:{n}")
                if isinstance(v, str):
                    L.append(f"* {task} {c}, {n}: {v}")
    novel = cls[(cls.task == "alert") & (cls.train_lines == 0)] if "alert" in tasks else pd.DataFrame()
    if len(novel):
        L += ["", "## Alert types that are new in the test period", "",
              f"{len(novel)} alert types ({int(novel.test_lines.sum()):,} test lines) have no training line; a closed-set "
              "model can only map them to known classes:", ""]
        for n, dist in s.get("novel_predicted_as", {}).items():
            L.append(f"* {n}: " + ", ".join(f"{k} {v:.0%}" for k, v in dist.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="bgl")
    ap.add_argument("--split", default="C")
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/error_analysis"))
    a = ap.parse_args(argv)
    s = analyse(a.corpus, a.split, a.preds_dir, a.out_dir)
    print(json.dumps({k: v for k, v in s.items() if k != "concentration"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
