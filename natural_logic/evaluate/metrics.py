"""The metrics of the paper, on numpy arrays."""
from __future__ import annotations

import numpy as np

from ..relations import EQUIVALENCE, NUM_RELATIONS

# the three-way class of each relation: entailment 0, contradiction 1, neutral 2
THREE_WAY = np.array([0, 0, 2, 1, 1, 2, 2])
THREE_WAY_NAMES = ("entailment", "contradiction", "neutral")


def f1_per_class(pred: np.ndarray, gold: np.ndarray) -> dict[int, float]:
    """F1 of every relation that occurs in gold."""
    out = {}
    for c in range(NUM_RELATIONS):
        if not (gold == c).any():
            continue
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        out[c] = 2 * tp / (2 * tp + fp + fn)
    return out


def macro_f1(pred: np.ndarray, gold: np.ndarray) -> float:
    """Mean F1 over the relations that occur in gold."""
    return float(np.mean(list(f1_per_class(pred, gold).values())))


def set_accuracy(pred: np.ndarray, allowed: list[set[int]]) -> float:
    """Share of predictions inside the row's set of allowed relations."""
    return float(np.mean([int(p) in a for p, a in zip(pred, allowed)]))


def best_constant(allowed: list[set[int]]) -> float:
    """Set accuracy of the best answer that ignores the pair."""
    return max(float(np.mean([r in a for a in allowed])) for r in range(NUM_RELATIONS))


def three_way_accuracy(pred: np.ndarray, gold3: np.ndarray) -> float:
    """The seven-way prediction collapsed to entailment / contradiction / neutral."""
    return float((THREE_WAY[pred] == gold3).mean())


def class_meets_set(pred3: np.ndarray, allowed: list[set[int]]) -> np.ndarray:
    """Is the predicted three-way class one that the label set allows?"""
    return np.array([bool({r for r in range(NUM_RELATIONS) if THREE_WAY[r] == c} & a)
                     for c, a in zip(pred3, allowed)])


def equivalence_share(pred: np.ndarray, gold3: np.ndarray) -> float:
    """Share of gold entailments predicted as equivalence."""
    entail = gold3 == 0
    return float((pred[entail] == EQUIVALENCE).mean())


def expected_calibration_error(probs: np.ndarray, right: np.ndarray, bins: int = 15) -> float:
    """|accuracy - mean confidence| of the top prediction per confidence bin,
    weighted by the bin's share."""
    conf = probs.max(1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for k in range(bins):
        sel = idx == k
        if sel.any():
            ece += sel.mean() * abs(right[sel].mean() - conf[sel].mean())
    return float(ece)

