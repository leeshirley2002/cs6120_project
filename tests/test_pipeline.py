"""pytest -q   (builds a synthetic corpus in a temp dir; ~30 s)"""
from __future__ import annotations

import importlib
import random

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from triage import masking
from triage.drain import Drain, fit_templates


# ----------------------------------------------------------------------------- masking
@pytest.mark.parametrize("raw,m7", [
    ("Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
     "Receiving block <BLK> src: <IP> dest: <IP>"),
    ("CE sym 19, at 0x0fea41c0, mask 0x20", "CE sym <NUM>, at <HEX>, mask <HEX>"),
    ("[instance: 3edec1e4-9678-4a3a-a21b-a145a4ee5e61] Took 19.84 seconds to build instance.",
     "[instance: <UUID>] Took <NUM> seconds to build instance."),
])
def test_report_examples(raw, m7):  # Appendix A of the preliminary report
    assert masking.mask_m7(raw) == m7


def test_m5_keeps_numbers_and_blocks():
    assert masking.mask_m5("PacketResponder 1 for block blk_123 terminating") == \
        "PacketResponder 1 for block blk_123 terminating"


def test_masking_details():
    assert masking.mask_m7("mac 00:11:22:33:44:55 node R02-M1-N0") == "mac <HEX> node R02-M1-N0"
    assert masking.mask_m7("file /mnt/hadoop/dfs/x ./rel/p") == "file <PATH> <PATH>"
    assert masking.mask_m7("at 2005-06-03-15.42.50.675872 and 12:01:33") == "at <TIMESTAMP> and <TIMESTAMP>"
    assert masking.mask_m7("id 113d3a99c3da401fbd62cc2caa5b96d2 ok") == "id <HEX> ok"
    assert masking.template_group("x <NUM> y <HEX> core.2275") == "x <*> y <*> core.0"


def test_num_after_dot():  # BGL "generating core.N": 36% of lines, must be one M7 message
    assert masking.mask_m7("generating core.304") == "generating core.<NUM>"
    assert masking.mask_m7("tlb error.........0") == "tlb error.........<NUM>"
    assert masking.mask_m7("version 1.2.3 took 1.5 s") == "version 1.2.3 took <NUM> s"


# ----------------------------------------------------------------------------- drain
def test_drain_merges_variable_tokens():
    ids, tmpls = fit_templates(["Took <NUM> seconds to build instance a1",
                                "Took <NUM> seconds to build instance b2",
                                "Instance shutdown by itself"])
    assert ids[0] == ids[1] != ids[2]
    assert tmpls[ids[0]] == "Took <NUM> seconds to build instance <*>"


def test_drain_match_does_not_update():
    d = Drain()
    a = d.add("open file foo now")
    assert d.match("open file foo now") == a
    assert d.match("completely different line here x") is None


# ----------------------------------------------------------------------------- metrics
def test_metrics_match_sklearn():
    from triage.evaluate import classification_metrics, macro_pr_auc
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = rng.integers(0, 6, 300)
        p = np.where(rng.random(300) < .6, g, rng.integers(0, 8, 300))
        w = rng.random(300) + .1
        present = np.unique(g)
        m = classification_metrics(g, p, w)
        assert m["macro_f1"] == pytest.approx(f1_score(g, p, labels=present, average="macro",
                                                       sample_weight=w, zero_division=0))
        if set(np.unique(p)) <= set(present):
            assert m["bal_acc"] == pytest.approx(balanced_accuracy_score(g, p, sample_weight=w))
        s = rng.random((300, 8))
        ref = np.mean([average_precision_score(g == c, s[:, c], sample_weight=w) for c in present])
        assert macro_pr_auc(g, s, w) == pytest.approx(ref)


# ----------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def corpus(tmp_path_factory, monkeypatch_module):
    root = tmp_path_factory.mktemp("data")
    monkeypatch_module.setenv("TRIAGE_DATA", str(root))
    import tests.synthetic as syn
    syn.write_all(root / "raw", seed=1)
    from triage.prepare import prepare
    from triage.splits import build_splits
    from triage.tickets import prepare_tickets
    log = lambda *a: None
    for c in ("bgl", "hdfs", "openstack"):
        prepare(c, log=log)
    prepare_tickets(root / "raw" / "tickets.csv", log=log)
    for c in ("bgl", "hdfs", "openstack", "tickets", "hdfs_sessions"):
        build_splits(c, seeds=(0, 1), log=log)
    return root


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_events_consistent(corpus):
    from triage.io import load_events, load_messages
    ev = load_events("bgl")
    raw, m7 = load_messages("bgl", "raw"), load_messages("bgl", "m7")
    i = np.random.default_rng(0).integers(0, len(ev), 200)
    for r, k in zip(ev["raw_id"].to_numpy()[i], ev["m7_id"].to_numpy()[i]):
        assert masking.mask_m7(raw[r]) == m7[k]
    assert (ev["ts"].astype(str).to_numpy()[:-1] <= ev["ts"].astype(str).to_numpy()[1:]).mean() > .99
    os_ev = load_events("openstack")
    assert os_ev["ts"].is_monotonic_increasing  # three files merged in time order


def test_split_invariants(corpus):
    from triage.io import TEST, TRAIN, VAL, load_events, load_split
    ev = load_events("bgl")
    c = load_split("bgl", "C", ev)
    assert (np.diff(c) >= 0).all() and (c == TRAIN).mean() == pytest.approx(.7, abs=.01)
    for s in ("T_s0", "T_s1"):
        t = load_split("bgl", s, ev)
        tr = set(ev.tmpl_id[t == TRAIN])
        assert not tr & set(ev.tmpl_id[t == TEST]) and not tr & set(ev.tmpl_id[t == VAL])
        assert (t == TEST).sum() > 0
    r0, r1 = load_split("bgl", "R_s0", ev), load_split("bgl", "R_s1", ev)
    assert (r0 != r1).any() and abs((r0 == TEST).mean() - .15) < .02


def test_split_files_are_reproducible(corpus):
    from triage.io import load_split
    from triage.splits import random_split, template_disjoint_split
    from triage.io import load_events
    ev = load_events("bgl")
    assert (random_split(ev[["component", "level", "alert"]], 0) == load_split("bgl", "R_s0")).all()
    a, _ = template_disjoint_split(ev["tmpl_id"].to_numpy(), ev["alert"], 1)
    assert (a == load_split("bgl", "T_s1")).all()


def test_baselines_and_evaluator(corpus, tmp_path):
    from triage.baselines import run_one
    from triage.data import load_task
    from triage.evaluate import evaluate, read_predictions, write_predictions
    from triage.io import TEST, load_events, load_split
    res = tmp_path / "results.csv"
    td = load_task("bgl", "component", "m7", "C")
    row = run_one(td, "word", "svm", False, str(res), tmp_path / "preds", latency=False, log=lambda *a: None)
    assert 0 < row["macro_f1"] <= 1
    out = pd.read_csv(res)
    assert set(out.subset) >= {"all", "seen_msg", "unseen_msg"} and set(out.level) == {"line", "type"}

    # msg_id-keyed and row_id-keyed predictions give identical numbers
    p = read_predictions(next((tmp_path / "preds").rglob("*.csv.gz")))
    ev = load_events("bgl")
    test_rows = np.flatnonzero(load_split("bgl", "C", ev) == TEST)
    by_msg = p.set_index("msg_id")["pred"]
    pr = pd.DataFrame({"row_id": test_rows, "pred": by_msg.reindex(ev.m7_id.to_numpy()[test_rows]).to_numpy()})
    a = evaluate("bgl", "component", "C", p, results_path=None, verbose=False)
    b = evaluate("bgl", "component", "C", pr, results_path=None, verbose=False)
    pd.testing.assert_series_equal(a.macro_f1, b.macro_f1)

    # type level = each unique message counted once
    gold = ev.component.astype(str).to_numpy()[test_rows]
    pred = pr.pred.to_numpy()
    m7 = ev.m7_id.to_numpy()[test_rows]
    per_msg = pd.DataFrame({"m": m7, "ok": gold == pred}).groupby("m").ok.mean().mean()
    assert a.query("subset=='all' and level=='type'").acc.iloc[0] == pytest.approx(per_msg)

    # a perfect predictor reaches 1.0 everywhere
    perfect = pd.DataFrame({"row_id": test_rows, "pred": gold})
    e = evaluate("bgl", "component", "C", perfect, results_path=None, verbose=False)
    assert (e.acc == 1).all()

    with pytest.raises(ValueError, match="no prediction"):
        evaluate("bgl", "component", "C", p.iloc[:3], results_path=None, verbose=False)


def test_open_set_on_chronological(corpus):
    from triage.evaluate import evaluate
    from triage.io import TEST, TRAIN, load_events, load_split
    ev = load_events("bgl")
    a = load_split("bgl", "C", ev)
    novel = set(ev.alert[a == TEST]) - set(ev.alert[a == TRAIN])
    assert novel, "synthetic BGL should have alert types that only appear late"
    test_rows = np.flatnonzero(a == TEST)
    is_novel = ev.alert.to_numpy()[test_rows].astype(str)
    is_novel = np.isin(is_novel, list(novel))
    conf = np.where(is_novel, 0.2, 0.9)  # a model that is unsure exactly on novel classes
    preds = pd.DataFrame({"row_id": test_rows, "pred": "normal", "conf": conf})
    r = evaluate("bgl", "alert", "C", preds, results_path=None, verbose=False).query("subset=='all'")
    assert r.novel_auroc.iloc[0] == pytest.approx(1.0)
    assert r.f1_cap.iloc[0] < 1


def test_tickets_and_sessions(corpus):
    from triage.data import load_task
    td = load_task("tickets", "queue", "m7", "R_s0")
    assert len(td.classes) == 5 and td.train.weight.eq(1).all()
    assert all(not t.startswith("Issue") or "\n" in t for t in td.train.text.head(20))
    ts = load_task("hdfs_sessions", "anomaly", "m7", "C")
    assert set(ts.classes) <= {"anomaly", "normal"}


def test_type_level_weights_sum_to_one(corpus):
    from triage.data import load_task
    td = load_task("bgl", "alert", "m7", "R_s0")
    assert td.train.groupby("msg_id").weight.sum().round(9).eq(1).all()
