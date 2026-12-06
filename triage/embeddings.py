"""Static word embeddings for the TextCNN, trained on the training split only.

    from triage.embeddings import tokenize, train_vectors, build_vocab

Word2Vec (skip-gram) and FastText (skip-gram + character 3-6-grams) are trained with gensim on
the unique training messages of the split, never on validation or test text: under C and T,
pre-training on the whole log would leak the unseen test templates into the embeddings.
General-domain vectors (GoogleNews, Common Crawl) cover almost none of the log vocabulary
(placeholders, component names, identifiers), so in-domain vectors are the meaningful
"pre-trained" input here.

OOV handling is the point of the comparison: a token unseen in training gets the <unk> row
under Word2Vec / random init, but FastText composes a vector from its character n-grams.
Vectors are cached under $TRIAGE_DATA/emb_cache/ (one file per corpus/view/split/kind).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from .io import data_root

TOKEN_RE = re.compile(r"<[a-z]+>|\w+")  # applied to lowercased text: same tokens as word TF-IDF
PAD, UNK = "<pad>", "<unk>"
KINDS = ("w2v", "ft", "rand")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def train_vectors(kind: str, sentences: list[list[str]], dim: int = 100, seed: int = 0, epochs: int | None = None):
    """gensim KeyedVectors (w2v) or FastTextKeyedVectors (ft) for these token lists."""
    from gensim.models import FastText, Word2Vec
    n_tok = sum(len(s) for s in sentences)
    if epochs is None:  # small corpora (BGL M7 has a few thousand messages) need more passes
        epochs = int(np.clip(2_000_000 / max(n_tok, 1), 5, 50))
    common = dict(vector_size=dim, window=5, min_count=1, sg=1, epochs=epochs, seed=seed,
                  workers=1 if n_tok < 2_000_000 else 4)
    if kind == "w2v":
        return Word2Vec(sentences, **common).wv
    if kind == "ft":
        return FastText(sentences, min_n=3, max_n=6, **common).wv
    raise ValueError(kind)


def cached_vectors(corpus: str, view: str, split: str, kind: str, sentences, dim: int = 100, seed: int = 0):
    from gensim.models import KeyedVectors
    path = data_root() / "emb_cache" / corpus / view / split / f"{kind}_d{dim}_s{seed}.kv"
    if path.exists():
        return KeyedVectors.load(str(path))
    kv = train_vectors(kind, sentences, dim, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    kv.save(str(path))
    return kv


class Vocab:
    """Token -> row of the embedding matrix. Row 0 = <pad>, row 1 = <unk>."""

    def __init__(self, tokens):
        self.itos = [PAD, UNK] + [t for t in tokens if t not in (PAD, UNK)]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def ids(self, toks: list[str]) -> list[int]:
        return [self.stoi.get(t, 1) for t in toks]


def build_vocab(train_texts, other_texts, kind: str, kv=None, dim: int = 100, seed: int = 0):
    """Vocab + embedding matrix (float32, len(vocab) x dim).

    Training tokens get their trained vector (random for kind='rand'). For FastText, tokens that
    only occur in validation/test text are added too, with the vector composed from their
    character n-grams (no test labels are used); for Word2Vec / rand they map to <unk>.
    """
    cnt = Counter(t for s in train_texts for t in tokenize(s))
    tokens = [t for t, _ in cnt.most_common()]
    if kind == "ft":
        seen = set(tokens)
        extra = sorted({t for s in other_texts for t in tokenize(s)} - seen)
        tokens += extra
    vocab = Vocab(tokens)
    rng = np.random.default_rng(seed)
    emb = np.zeros((len(vocab), dim), dtype=np.float32)
    if kind == "rand":
        emb[2:] = rng.uniform(-0.25, 0.25, size=(len(vocab) - 2, dim))  # Kim (2014) CNN-rand
    else:
        for i, t in enumerate(vocab.itos[2:], start=2):
            if kind == "ft" or t in kv.key_to_index:
                emb[i] = kv[t]
    return vocab, emb


def oov_rate(train_texts, test_texts) -> float:
    seen = {t for s in train_texts for t in tokenize(s)}
    toks = [t for s in test_texts for t in tokenize(s)]
    return float(np.mean([t not in seen for t in toks])) if toks else 0.0
