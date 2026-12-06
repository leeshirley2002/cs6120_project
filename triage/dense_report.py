"""Summary tables for the dense-model and imbalance results (markdown + LaTeX for the paper).

    python -m triage.dense_report        # -> results/dense_summary.md, paper/xinwei_tables.tex

Reads results/results_dense.csv (this track) and results/results.csv (shared linear
baselines). Macro-F1 in %, subset "all", line level unless stated; T = mean ± sd over T_s0-4;
tickets = mean ± sd over R_s0-2; BGL C TextCNN rows are train seed 0 unless "(3 seeds)".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DENSE = "results/results_dense.csv"
BASE = "results/results.csv"
TASKS_BGL = ["component", "severity", "alert"]
TEXTCNN = ["textcnn-rand", "textcnn-w2v-frozen", "textcnn-w2v", "textcnn-ft-frozen", "textcnn-ft"]
LOSSES = ["ce", "cw", "cwsqrt", "focal1", "focal2"]
BERT_LOSSES = ["ce", "cw", "focal2"]  # scripts/run_xinwei_transformers.sh (CPU budget)
NICE = {"textcnn-rand": "TextCNN, random init", "textcnn-w2v-frozen": "TextCNN, Word2Vec frozen",
        "textcnn-w2v": "TextCNN, Word2Vec fine-tuned", "textcnn-ft-frozen": "TextCNN, FastText frozen",
        "textcnn-ft": "TextCNN, FastText fine-tuned", "word-svm": "Word SVM (baseline)",
        "char-svm": "Char SVM (baseline)", "word-lr": "Word LR (baseline)", "char-lr": "Char LR (baseline)",
        "word-softmax": "Word softmax regression", "char-softmax": "Char softmax regression",
        "bert-base": "BERT-base"}
LOSS_NICE = {"ce": "CE", "cw": "class weights", "cwsqrt": "sqrt class weights", "focal1": "focal γ=1",
             "focal2": "focal γ=2"}


def load(dense=DENSE, base=BASE) -> pd.DataFrame:
    frames = []
    for p in (base, dense):
        if Path(p).exists():
            frames.append(pd.read_csv(p))
    r = pd.concat(frames, ignore_index=True)
    r["train_seed"] = r["notes"].astype(str).str.extract(r"train_seed=(\d+)")[0].fillna("0").astype(int)
    # linear baselines: "+cw" in the model name -> loss column
    cw = r["model"].astype(str).str.endswith("+cw")
    r.loc[cw, "loss"] = "cw"
    r.loc[cw, "model"] = r.loc[cw, "model"].str[:-3]
    r["macro_f1"] *= 100
    r = r.drop_duplicates(["corpus", "task", "split", "view", "model", "loss", "train_seed", "subset", "level"], keep="last")
    return r


def cell(v: pd.Series, sd: bool) -> str:
    v = v.dropna()
    if v.empty:
        return "–"
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if sd and len(v) > 1 else f"{v.mean():.1f}"


def grid(r, corpus, tasks, rows, split_sel, level="line", subset="all", loss="ce", view="m7", seed0=True):
    q = r[(r.corpus == corpus) & (r.level == level) & (r.subset == subset) & (r.view == view)]
    out = {}
    for model, lss in rows:
        line = {}
        for task in tasks:
            for name, (pat, sd) in split_sel.items():
                s = q[(q.model == model) & (q.loss == lss) & (q.task == task) & q.split.str.match(pat)]
                if seed0 and name == "C":
                    s = s[s.train_seed == 0]
                line[(task, name)] = cell(s["macro_f1"], sd)
        out[(model, lss)] = line
    df = pd.DataFrame(out).T
    df.index = [NICE.get(m, m) + ("" if l == loss else f" + {LOSS_NICE.get(l, l)}") for m, l in out]
    return df


def to_md(df: pd.DataFrame) -> str:
    cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    L = ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for i, row in df.iterrows():
        L.append(f"| {i} | " + " | ".join(map(str, row.values)) + " |")
    return "\n".join(L)


def to_tex(df: pd.DataFrame, caption: str, label: str, star: bool = False) -> str:
    env = "table*" if star else "table"
    top = df.columns.get_level_values(0) if isinstance(df.columns, pd.MultiIndex) else None
    sub = df.columns.get_level_values(1) if top is not None else df.columns
    L = [f"\\begin{{{env}}}[t]", "\\centering", "\\small", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{l" + "c" * len(df.columns) + "}", "\\toprule"]
    if top is not None:
        groups, start = [], 0
        top = list(top)
        for i in range(1, len(top) + 1):
            if i == len(top) or top[i] != top[start]:
                groups.append((top[start], start, i))
                start = i
        L.append(" & " + " & ".join(f"\\multicolumn{{{b - a}}}{{c}}{{{g}}}" for g, a, b in groups) + " \\\\")
        L.append("".join(f"\\cmidrule(lr){{{a + 2}-{b + 1}}}" for g, a, b in groups))
    L.append("Model & " + " & ".join(map(str, sub)) + " \\\\")
    L.append("\\midrule")
    for i, row in df.iterrows():
        L.append(str(i).replace("γ", "$\\gamma$").replace("±", "$\\pm$") + " & "
                 + " & ".join(str(v).replace("±", "$\\pm$").replace("–", "--") for v in row.values) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\end{{{env}}}", ""]
    return "\n".join(L)


def per_class_recall(path="results/per_class_dense.csv"):
    if not Path(path).exists():
        return None
    pc = pd.read_csv(path)
    pc = pc[(pc.corpus == "bgl") & (pc.split == "C") & (pc.view == "m7") & (pc.train_seed == 0)]
    want = [("component", "MONITOR"), ("severity", "FAILURE"), ("severity", "SEVERE"), ("component", "HARDWARE")]
    rows = {}
    for model, loss in [(m, l) for m in ("word-softmax", "textcnn-ft", "bert-base") for l in (BERT_LOSSES if m == "bert-base" else LOSSES)]:
        s = pc[(pc.model == model) & (pc.loss == loss)]
        if s.empty:
            continue
        rows[NICE[model] + f" + {LOSS_NICE[loss]}"] = {
            f"{t} {c}": (f"{100 * s[(s.task == t) & (s.label == c)].recall.iloc[0]:.1f}"
                         if len(s[(s.task == t) & (s.label == c)]) else "–") for t, c in want}
    return pd.DataFrame(rows).T if rows else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", default="results/dense_summary.md")
    ap.add_argument("--tex", default="paper/xinwei_tables.tex")
    a = ap.parse_args(argv)
    r = load()
    CT = {"C": ("^C$", False), "T": ("^T_s", True)}
    md = ["# Dense models and class imbalance: summary", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    tex = ["% Generated by python -m triage.dense_report (do not edit by hand)", ""]

    # 1. representations
    rows = [("word-svm", "ce"), ("char-svm", "ce")] + [(m, "ce") for m in TEXTCNN]
    t1 = grid(r, "bgl", TASKS_BGL, rows, CT)
    md += ["## 1. BGL: TextCNN vs linear baselines (M7, cross-entropy)", "", to_md(t1), ""]
    tex.append(to_tex(t1, "BGL line-level macro-F1 (\\%) on the M7 view with cross-entropy. C: chronological split; "
                          "T: template-disjoint, mean $\\pm$ sd over five seeds. TextCNN embeddings are trained on the "
                          "training split only.", "tab:dense-main", star=True))
    t1t = grid(r, "bgl", TASKS_BGL, rows, CT, level="type")
    md += ["Type level (each unique test message once):", "", to_md(t1t), ""]
    seeds = grid(r, "bgl", TASKS_BGL, [(m, "ce") for m in TEXTCNN], {"C": ("^C$", True)}, seed0=False)
    md += ["BGL C over train seeds 0-2 (mean ± sd):", "", to_md(seeds), ""]

    # 2. unseen messages / templates under C
    sub = {}
    for subset in ("seen_msg", "unseen_msg", "unseen_tmpl"):
        g = grid(r, "bgl", ["severity", "alert"], rows, {"C": ("^C$", False)}, subset=subset)
        g.columns = [f"{t} {subset}" for t, _ in g.columns]
        sub[subset] = g
    md += ["## 2. BGL C by subset (line-level macro-F1)", "", to_md(pd.concat(sub.values(), axis=1)), ""]

    # 3. raw view on C
    parts = []
    for v in ("m7", "raw"):
        g = grid(r, "bgl", TASKS_BGL, rows, {"C": ("^C$", False)}, view=v)
        g.columns = pd.MultiIndex.from_tuples([(t, v) for t, _ in g.columns])
        parts.append(g)
    t3 = pd.concat(parts, axis=1)[[(t, v) for t in TASKS_BGL for v in ("m7", "raw")]]
    md += ["## 3. BGL C: M7 vs raw view", "", to_md(t3), ""]
    tex.append(to_tex(t3, "BGL C, line-level macro-F1 (\\%) on the masked (M7) and raw views (cross-entropy, train "
                          "seed 0).", "tab:dense-raw", star=True))
    oov = r[(r.corpus == "bgl") & (r.split == "C") & r.model.str.startswith("textcnn") & (r.subset == "all")
            & (r.level == "line")].copy()
    oov["test_oov"] = oov["notes"].astype(str).str.extract(r"test_oov=([\d.]+)")[0].astype(float)
    md += ["Test-token OOV rate w.r.t. the training split: " + ", ".join(
        f"{v}: {100 * oov[oov.view == v].test_oov.median():.1f}%" for v in ("m7", "raw") if (oov.view == v).any()), ""]

    # 4. losses
    lrows = [("word-svm", "ce"), ("word-svm", "cw")] + [("word-softmax", l) for l in LOSSES] + \
            [("textcnn-ft", l) for l in LOSSES] + [("bert-base", l) for l in BERT_LOSSES]
    t4 = grid(r, "bgl", TASKS_BGL, lrows, CT)
    md += ["## 4. BGL: class-imbalance losses", "", to_md(t4), ""]
    tex.append(to_tex(t4, "Class-imbalance losses on BGL (line-level macro-F1, \\%, M7). Class weights are inverse "
                          "class frequencies of the type-level training mass (as the linear ``+cw'' baselines); sqrt: "
                          "their square root; focal: \\citet{lin2017focal}. C: train seed 0; T: mean $\\pm$ sd over five "
                          "seeds.", "tab:dense-loss", star=True))
    known = grid(r, "bgl", ["alert"], lrows, {"C": ("^C$", False)}, subset="known_class")
    md += ["BGL C alert type, known classes only (novel classes cannot be helped by any loss):", "", to_md(known), ""]
    pcr = per_class_recall()
    if pcr is not None:
        md += ["Recall (%) of rare / shifted classes, BGL C:", "", to_md(pcr), ""]
        tex.append(to_tex(pcr, "Recall (\\%) of rare or shifted classes on BGL C (train seed 0).", "tab:dense-recall"))

    # 5. tickets
    trow = [("word-svm", "ce"), ("char-svm", "ce"), ("word-lr", "ce"), ("word-svm", "cw")] + \
           [(m, "ce") for m in TEXTCNN] + [("word-softmax", l) for l in LOSSES] + [("textcnn-ft", l) for l in LOSSES[1:]] + \
           [("bert-base", l) for l in LOSSES]
    t5 = grid(r, "tickets", ["priority", "queue"], trow, {"R": ("^R_s", True)})
    md += ["## 5. Support tickets (random splits R_s0-2, mean ± sd)", "", to_md(t5), ""]
    tex.append(to_tex(t5, "Support tickets: test macro-F1 (\\%), mean $\\pm$ sd over three random splits.",
                      "tab:dense-tickets"))

    # 6. cost
    q = r[(r.corpus == "bgl") & (r.split == "C") & (r.subset == "all") & (r.level == "line") & (r.task == "component")
          & (r.loss == "ce") & (r.train_seed == 0)]
    cost = q.groupby(["model", "view"])[["latency_ms", "peak_mem_mb"]].mean()
    cost = cost.apply(lambda c: c.map(lambda x: "–" if pd.isna(x) else f"{x:.4g}"))
    cost.index = [f"{NICE.get(m, m)} ({v})" for m, v in cost.index]
    md += ["## 6. Inference cost (BGL component, C, CPU)", "",
           "ms per line (batched, one thread) and MB (model parameters + peak RSS growth during inference; "
           "empty for the LIBLINEAR baselines).", "", to_md(cost), ""]

    # 7. sanity corpora
    s = r[r.corpus.isin(["openstack", "hdfs", "hdfs_sessions"]) & (r.split == "C") & (r.subset == "all")
          & (r.level == "line") & (r.loss == "ce")]
    if len(s):
        pv = s.pivot_table(index="model", columns=["corpus", "task"], values="macro_f1", aggfunc="mean").round(1)
        pv.index = [NICE.get(m, m) for m in pv.index]
        md += ["## 7. Sanity-check corpora (C, M7)", "", to_md(pv.fillna("–")), ""]

    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {a.md} and {a.tex}")


if __name__ == "__main__":
    sys.exit(main())
