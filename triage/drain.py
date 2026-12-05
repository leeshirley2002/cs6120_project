"""A small, dependency-free implementation of Drain (He et al., 2017).

We run it on unique M7 messages (BGL has ~7K, HDFS 54), so speed is a non-issue;
what matters is that it is deterministic: messages are processed in order of first
occurrence, so the same events table always yields the same template ids.

Parameters follow the Drain paper / drain3 defaults: tree depth 4, similarity
threshold 0.5, at most 100 children per internal node. One change: placeholder tokens
are ignored in the similarity (see Drain._similarity). Higher thresholds were tried on the
labelled samples and split BGL's true templates apart (~930 of 2,000 lines), which would
leak templates across a template-disjoint split, so 0.5 stays.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WILDCARD = "<*>"
_HAS_DIGIT = re.compile(r"\d")
_TOKEN_SPLIT = re.compile(r"\s+")
_PLACEHOLDER = re.compile(r"<(?:TIMESTAMP|UUID|IP|PATH|HEX|BLK|NUM)>")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(text.strip()) if t]


def _is_variable(tok: str) -> bool:
    # digits or an existing placeholder: route through the wildcard branch
    return bool(_HAS_DIGIT.search(tok)) or (tok.startswith("<") and tok.endswith(">"))


@dataclass
class Cluster:
    cid: int
    template: list[str]
    size: int = 0


@dataclass
class _Node:
    children: dict = field(default_factory=dict)
    clusters: list = field(default_factory=list)


class Drain:
    def __init__(self, depth: int = 4, sim_th: float = 0.5, max_children: int = 100):
        if depth < 3:
            raise ValueError("depth must be >= 3")
        self.max_prefix = depth - 2
        self.sim_th = sim_th
        self.max_children = max_children
        self.root = _Node()
        self.clusters: list[Cluster] = []

    # -- tree search -----------------------------------------------------------
    def _leaf(self, tokens: list[str], create: bool) -> _Node | None:
        node = self.root.children.get(len(tokens))
        if node is None:
            if not create:
                return None
            node = self.root.children[len(tokens)] = _Node()
        for tok in tokens[: self.max_prefix]:
            key = WILDCARD if _is_variable(tok) else tok
            if key in node.children:
                node = node.children[key]
                continue
            if not create:
                if WILDCARD in node.children:
                    node = node.children[WILDCARD]
                    continue
                return None
            # keep one slot free for the wildcard branch
            room = self.max_children - (0 if WILDCARD in node.children else 1)
            if key == WILDCARD or len(node.children) < room:
                node = node.children.setdefault(key, _Node())
            else:
                node = node.children.setdefault(WILDCARD, _Node())
        return node

    @staticmethod
    def _similarity(template: list[str], tokens: list[str]) -> tuple[float, int]:
        """Share of equal constant tokens. Unlike vanilla Drain, masking placeholders (<UUID>,
        "<IP>]", ...) are left out of the count: they match everywhere and carry no signal, so
        counting them merged e.g. "[instance: <UUID>] VM Paused" with "... VM Resumed".
        On Loghub's labelled 2k samples this raises OpenStack grouping accuracy 0.807 -> 0.839
        and leaves BGL (0.971) and HDFS (0.998) unchanged (python -m triage.check_loghub)."""
        same = params = n = 0
        for a, b in zip(template, tokens):
            if a == WILDCARD:
                params += 1
            elif "<" in a and a == b and _PLACEHOLDER.search(a):
                continue
            else:
                n += 1
                same += a == b
        return (same / n if n else 1.0), params

    def _best(self, leaf: _Node, tokens: list[str]) -> Cluster | None:
        best, best_key = None, (-1.0, -1)
        for c in leaf.clusters:
            sim, params = self._similarity(c.template, tokens)
            if (sim, params) > best_key:
                best, best_key = c, (sim, params)
        if best is not None and best_key[0] >= self.sim_th:
            return best
        return None

    # -- public API --------------------------------------------------------------
    def add(self, text: str) -> int:
        tokens = tokenize(text)
        leaf = self._leaf(tokens, create=True)
        c = self._best(leaf, tokens)
        if c is None:
            c = Cluster(len(self.clusters), list(tokens))
            self.clusters.append(c)
            leaf.clusters.append(c)
        else:
            c.template = [a if a == b else WILDCARD for a, b in zip(c.template, tokens)]
        c.size += 1
        return c.cid

    def match(self, text: str) -> int | None:
        """Template id for a message without updating the model (None if no match)."""
        tokens = tokenize(text)
        leaf = self._leaf(tokens, create=False)
        if leaf is None:
            return None
        best, best_sim = None, -1.0
        for c in leaf.clusters:
            if len(c.template) != len(tokens):
                continue
            ok = all(a == WILDCARD or a == b for a, b in zip(c.template, tokens))
            if ok:
                sim, _ = self._similarity(c.template, tokens)
                if sim > best_sim:
                    best, best_sim = c, sim
        return None if best is None else best.cid

    def template(self, cid: int) -> str:
        return " ".join(self.clusters[cid].template)


def fit_templates(messages: list[str], **kw) -> tuple[list[int], list[str]]:
    """Cluster messages (in the given order). Returns (template id per message, template strings)."""
    d = Drain(**kw)
    ids = [d.add(m) for m in messages]
    return ids, [d.template(i) for i in range(len(d.clusters))]
