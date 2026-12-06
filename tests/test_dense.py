"""Tests for the dense / imbalance track: losses, embeddings, TextCNN, softmax-on-TF-IDF.
Runs on the synthetic corpus (pytest -q tests/test_dense.py, ~1 min; needs torch + gensim)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gensim")

from triage.losses import LossSpec, class_weights, make_loss  # noqa: E402


# ----------------------------------------------------------------------------- losses
def test_loss_names_parse():
    assert LossSpec.parse("ce") == LossSpec("ce", None, 0.0)
    assert LossSpec.parse("cw").class_weighting == "inverse"
    assert LossSpec.parse("cwsqrt").class_weighting == "sqrt"
    assert LossSpec.parse("focal2").gamma == 2.0
    s = LossSpec.parse("cw+focal1")
    assert (s.class_weighting, s.gamma) == ("inverse", 1.0)
    for bad in ("", "focal", "cw+cw", "foo"):
        with pytest.raises(ValueError):
            LossSpec.parse(bad)


def test_class_weights_match_baselines_and_have_mean_one():
    y = np.array([0, 0, 0, 1, 2, 2])
    w = np.array([1, 1, 1, .5, 1, 1.])
    cw = class_weights(y, w, 4, "inverse")
    tot = np.bincount(y, w, minlength=4)
    raw = w.sum() / (3 * tot[:3])                     # triage.baselines "balanced"
    assert np.allclose(cw[:3] / cw[0], raw / raw[0])  # same ratios
    assert (cw[y] * w).sum() / w.sum() == pytest.approx(1.0)
    assert np.allclose(class_weights(y, w, 4, None), 1)
    sq = class_weights(y, w, 4, "sqrt")
    assert sq[1] / sq[0] == pytest.approx(np.sqrt(cw[1] / cw[0]))


def test_ce_and_focal_values():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = torch.tensor([0, 0, 1])
    w = torch.tensor([1.0, 2.0, 1.0])
    ce = make_loss(LossSpec.parse("ce"), y.numpy(), w.numpy(), 2)(logits, y, w)
    ref = (torch.nn.functional.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum()
    assert ce.item() == pytest.approx(ref.item(), rel=1e-6)
    f2 = make_loss(LossSpec.parse("focal2"), y.numpy(), w.numpy(), 2)(logits, y, w)
    p = torch.softmax(logits, 1)[torch.arange(3), y]
    ref2 = (((1 - p) ** 2) * -torch.log(p) * w).sum() / w.sum()
    assert f2.item() == pytest.approx(ref2.item(), rel=1e-5)
    assert f2.item() < ce.item()  # focal down-weights every example


# ----------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("data")
    mp.setenv("TRIAGE_DATA", str(root))
    import tests.synthetic as syn
    syn.write_all(root / "raw", seed=2)
    from triage.prepare import prepare
    from triage.splits import build_splits
    prepare("bgl", log=lambda *a: None)
    build_splits("bgl", seeds=(0,), log=lambda *a: None)
    yield root
    mp.undo()


def test_embeddings_oov_handling(corpus):
    from triage.data import load_task
    from triage.embeddings import build_vocab, tokenize, train_vectors
    td = load_task("bgl", "severity", "raw", "C")
    tr = td.train.drop_duplicates("msg_id")["text"].tolist()
    other = td.test["text"].tolist()
    kv = train_vectors("ft", [tokenize(t) for t in tr], dim=16, epochs=2)
    v_ft, e_ft = build_vocab(tr, other, "ft", kv, dim=16)
    kvw = train_vectors("w2v", [tokenize(t) for t in tr], dim=16, epochs=2)
    v_w, e_w = build_vocab(tr, other, "w2v", kvw, dim=16)
    unseen = {t for s in other for t in tokenize(s)} - {t for s in tr for t in tokenize(s)}
    assert unseen, "raw synthetic test text should contain unseen identifiers"
    t = sorted(unseen)[0]
    assert t in v_ft.stoi and np.abs(e_ft[v_ft.stoi[t]]).sum() > 0      # FastText composes a vector
    assert v_w.ids([t]) == [1]                                           # Word2Vec maps it to <unk>
    assert e_w.shape == (len(v_w), 16) and not e_w[0].any()             # <pad> row is zero


@pytest.mark.parametrize("kind,freeze,loss", [("w2v", False, "ce"), ("ft", True, "focal2"), ("rand", False, "cw")])
def test_textcnn_end_to_end(corpus, tmp_path, kind, freeze, loss):
    from triage.data import load_task
    from triage.textcnn import run_one
    td = load_task("bgl", "component", "m7", "C")
    res, pc = tmp_path / "res.csv", tmp_path / "pc.csv"
    row = run_one(td, kind, freeze, loss, seed=0, dim=16, results=str(res), per_class=str(pc),
                  preds_dir=tmp_path / "preds", max_epochs=3, cost=True, log=lambda *a: None)
    assert 0 <= row["macro_f1"] <= 1 and row["latency_ms"] > 0
    out = pd.read_csv(res)
    assert set(out.model) == {f"textcnn-{kind}" + ("-frozen" if freeze else "")} and set(out.loss) == {loss}
    assert out.novel_auroc.notna().any() or out.f1_cap.iloc[0] == 1.0
    assert {"run_id", "label", "recall", "train_seed"} <= set(pd.read_csv(pc).columns)


def test_error_analysis(corpus, tmp_path):
    from triage.data import load_task
    from triage.error_analysis import analyse
    from triage.textcnn import run_one
    preds = tmp_path / "preds"
    for task in ("component", "severity", "alert"):
        run_one(load_task("bgl", task, "m7", "C"), "w2v", False, "ce", seed=0, dim=16, results=None,
                per_class=None, preds_dir=preds, max_epochs=2, cost=False, log=lambda *a: None)
    md = tmp_path / "ea.md"
    s = analyse("bgl", "C", preds, tmp_path / "ea", models=[("word-svm", "ce"), ("textcnn-w2v", "ce")], md_path=md)
    assert s["test_lines"] > 0 and {c["model"] for c in s["concentration"]} == {"word-svm", "textcnn-w2v"}
    top = pd.read_csv(tmp_path / "ea" / "bgl_C_top_errors.csv")
    assert (top.groupby(["task", "model"])["share_of_errors"].sum() <= 1 + 1e-3).all()  # csv keeps 4 decimals
    assert "## How concentrated are the errors?" in md.read_text(encoding="utf-8")


def test_finetune_tiny_transformer(corpus, tmp_path):
    pytest.importorskip("transformers")
    from triage.data import load_task
    from triage.finetune import run_one
    td = load_task("bgl", "severity", "m7", "C")
    try:
        row = run_one(td, "hf-internal-testing/tiny-random-bert", "focal2", results=str(tmp_path / "r.csv"),
                      per_class=str(tmp_path / "pc.csv"), preds_dir=tmp_path / "preds", epochs=1, log=lambda *a, **k: None)
    except OSError as e:  # no network / model not cached
        pytest.skip(f"tiny test model unavailable: {e}")
    assert 0 <= row["macro_f1"] <= 1
    out = pd.read_csv(tmp_path / "r.csv")
    assert set(out.loss) == {"focal2"} and out.notes.str.contains("loss-study").all()


def test_softmax_tfidf_and_skip_done(corpus, tmp_path):
    from triage.data import load_task
    from triage.softmax_tfidf import run_one
    from triage.textcnn import done_runs
    td = load_task("bgl", "severity", "m7", "T_s0")
    res = tmp_path / "res.csv"
    row = run_one(td, "word", "cwsqrt", seed=1, results=str(res), per_class=None,
                  preds_dir=tmp_path / "preds", log=lambda *a: None)
    assert 0 <= row["macro_f1"] <= 1
    assert ("bgl", "severity", "T_s0", "m7", "word-softmax", "cwsqrt", 1) in done_runs(str(res))
