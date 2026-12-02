"""The training losses.

For a row with label y and label set S (S = {y} for a definite row):

    cross-entropy   -log p_y
    set loss        -log sum_{r in S} p_r  +  lambda * (-log p_y)      (|S| > 1)
    primitive loss  binary cross-entropy of sigmoid(u_k) on the primitives k that
                    every member of S agrees on (all four for a definite row)

The relation loss L_rel of a batch is the mean of the cross-entropy over definite
rows and the set loss over set rows; with hard labels every row is definite. What
each model minimises:

    single-head, single-head-linear, hierarchical    L_rel(p)
    primitive-only                                   L_rel(softmax(M u))
    primitive-only-bce                               ALPHA * primitive loss
    dual-head (and its linear, bi-encoder and frozen-probe versions)
                                                     L_rel(p) + ALPHA * L_rel(softmax(M u))
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .architectures import Output

ALPHA = 0.3


def relation_loss(logits: torch.Tensor, labels: torch.Tensor, allowed: torch.Tensor,
                  label_weight: float) -> torch.Tensor:
    """logits (B, 7), labels (B,), allowed (B, 7) with 1 for every member of the set."""
    log_p = torch.log_softmax(logits.float(), dim=-1)
    ce = F.nll_loss(log_p, labels, reduction="none")
    is_set = allowed.sum(-1) > 1
    set_nll = -torch.logsumexp(log_p.masked_fill(allowed <= 0, float("-inf")), dim=-1)
    per_row = torch.where(is_set, set_nll + label_weight * ce, ce)
    return per_row.mean()


def primitive_loss(u: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """u (B, 4) primitive logits, targets (B, 4) in {0, 1}, or -1 where open."""
    fixed = targets >= 0
    return F.binary_cross_entropy_with_logits(u.float()[fixed], targets[fixed].float())


def total_loss(arch: str, out: Output, batch: dict, label_weight: float) -> torch.Tensor:
    labels, allowed = batch["label"], batch["allowed"]
    if arch == "primitive-only-bce":
        return ALPHA * primitive_loss(out.primitive_logits, batch["primitive_targets"])
    loss = relation_loss(out.relation_logits, labels, allowed, label_weight)
    if out.decoded_logits is not None:
        loss = loss + ALPHA * relation_loss(out.decoded_logits, labels, allowed, label_weight)
    return loss
