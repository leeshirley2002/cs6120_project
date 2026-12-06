"""Class-imbalance losses shared by every PyTorch model (TextCNN, softmax-on-TF-IDF, transformers).

    from triage.losses import LossSpec, make_loss
    spec = LossSpec.parse("focal2")                     # ce | cw | cwsqrt | focal1 | focal2 | cw+focal2
    loss_fn = make_loss(spec, td.train["y"], td.train["weight"], len(td.classes))
    loss = loss_fn(logits, batch["labels"], batch["weights"])

All losses are per-row weighted means, so they respect the type-level training weights of
triage.data (each unique message sums to 1): loss = sum_i w_i * c_{y_i} * l_i / sum_i w_i.

  ce        plain cross-entropy
  cw        cross-entropy with inverse class-frequency weights. Frequencies are the summed
            training weights, exactly the "+cw" definition of triage.baselines, so neural and
            linear "+cw" rows are comparable; weights are normalised to mean 1 over the training mass.
  cwsqrt    square root of the cw weights (a milder variant: BGL C has classes with 1-2 training
            messages, whose full inverse weights are in the thousands)
  focal<g>  focal loss (Lin et al., 2017): (1 - p_t)^g * CE, g in {1, 2}
  cw+focal<g>  both
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

LOSS_NAMES = ("ce", "cw", "cwsqrt", "focal1", "focal2", "cw+focal1", "cw+focal2")


@dataclass(frozen=True)
class LossSpec:
    name: str
    class_weighting: str | None  # None | "inverse" | "sqrt"
    gamma: float

    @staticmethod
    def parse(name: str) -> "LossSpec":
        if name == "ce":
            return LossSpec("ce", None, 0.0)
        weighting, gamma = None, 0.0
        for part in name.split("+"):
            focal = re.fullmatch(r"focal(\d+(?:\.\d+)?)", part)
            if part in ("cw", "cwsqrt") and weighting is None:
                weighting = "inverse" if part == "cw" else "sqrt"
            elif focal and gamma == 0.0:
                gamma = float(focal.group(1))
            else:
                raise ValueError(f"unknown loss {name!r}; use one of {LOSS_NAMES}")
        return LossSpec(name, weighting, gamma)


def class_weights(y, w, n_classes: int, scheme: str | None) -> np.ndarray:
    """Per-class multipliers (n_classes,), mean 1 over the training mass; ones if scheme is None."""
    y = np.asarray(y, dtype=int)
    w = np.asarray(w, dtype=float)
    if scheme is None:
        return np.ones(n_classes)
    tot = np.bincount(y, w, minlength=n_classes)
    present = tot > 0
    cw = np.ones(n_classes)
    cw[present] = w.sum() / (present.sum() * tot[present])  # = triage.baselines "balanced"
    if scheme == "sqrt":
        cw = np.sqrt(cw)
    elif scheme != "inverse":
        raise ValueError(scheme)
    cw /= (cw[y] * w).sum() / w.sum()  # mean 1 over the training mass: same loss scale as CE
    return cw


def make_loss(spec: LossSpec, y, w, n_classes: int):
    """Returns loss_fn(logits, labels, weights) -> scalar tensor."""
    import torch
    import torch.nn.functional as F

    cw = torch.as_tensor(class_weights(y, w, n_classes, spec.class_weighting), dtype=torch.float32)
    gamma = spec.gamma

    def loss_fn(logits, labels, weights):
        logp = F.log_softmax(logits.float(), dim=-1)
        nll = -logp.gather(1, labels.view(-1, 1)).squeeze(1)
        if gamma > 0:
            pt = torch.exp(-nll)
            nll = (1.0 - pt).clamp_min(0.0).pow(gamma) * nll
        per_row = nll * cw.to(logits.device)[labels] * weights
        return per_row.sum() / weights.sum().clamp_min(1e-12)

    loss_fn.spec = spec
    loss_fn.class_weights = cw
    return loss_fn
