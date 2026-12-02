"""Unit tests of the label readings, the losses and the relations.

    python tests/test_units.py
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from natural_logic.data.label_policy import reading, resolve  # noqa: E402
from natural_logic.model.inputs import primitive_targets  # noqa: E402
from natural_logic.model.losses import relation_loss  # noqa: E402
from natural_logic.relations import CONVERSE, RELATIONS, SIGNATURE  # noqa: E402


def test_signatures_define_the_relations():
    """Read A and B as sets of worlds over a small universe: each signature is the
    relation the set definitions give, and the converse swaps fwd and rev."""
    universe = range(4)
    subsets = [frozenset(s for s, keep in zip(universe, bits) if keep)
               for bits in product((0, 1), repeat=4)]
    proper = [s for s in subsets if 0 < len(s) < 4]
    for x, y in product(proper, proper):
        sig = (int(x <= y), int(y <= x), int(not x & y), int(len(x | y) == 4))
        assert sig in SIGNATURE
        r = SIGNATURE.index(sig)
        back = (int(y <= x), int(x <= y), sig[2], sig[3])
        assert SIGNATURE.index(back) == CONVERSE[r]


def test_primitive_targets_of_a_set():
    entail = (RELATIONS.index("equivalence"), RELATIONS.index("forward"))
    assert primitive_targets(entail) == [1, -1, 0, 0]


def test_readings():
    row = {"relation": "forward", "relation_set": ["equivalence", "forward"], "forced": "forward",
           "human_set": ["equivalence", "forward"], "set_kind": "entail"}
    inside = {**row, "llm": "equivalence", "llm_verdict": "inside"}
    outside = {**row, "llm": "independence", "llm_verdict": "independence"}
    unsure = {**row, "llm": "unsure", "llm_verdict": "unsure"}
    for policy in ("replace", "crowd", "drop"):
        assert resolve(inside, reading(policy)) == ("equivalence", ["equivalence", "forward"])
        assert resolve(unsure, reading(policy)) is None
    assert resolve(outside, reading("replace")) == ("independence", ["independence"])
    assert resolve(outside, reading("crowd")) == ("forward", ["equivalence", "forward"])
    assert resolve(outside, reading("drop")) is None
    assert resolve(inside, reading("crowd", forced=True)) == ("forward", ["equivalence", "forward"])
    assert resolve(unsure, reading("all")) == ("forward", ["equivalence", "forward"])
    mrpc = {**outside, "set_kind": "mrpc"}
    assert resolve(mrpc, reading("drop")) == ("independence", ["independence"])
    assert resolve(mrpc, reading("agree")) is None


def test_set_loss():
    logits = torch.randn(4, 7)
    labels = torch.tensor([1, 1, 3, 6])
    definite = torch.nn.functional.one_hot(labels, 7).float()
    ce = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.allclose(relation_loss(logits, labels, definite, 0.3), ce)
    allowed = definite.clone()
    allowed[0, 0] = 1                     # {equivalence, forward}
    p = torch.softmax(logits[0], -1)
    expected = (-torch.log(p[0] + p[1]) - 0.3 * torch.log(p[1])
                + torch.nn.functional.cross_entropy(logits[1:], labels[1:], reduction="sum")) / 4
    assert torch.allclose(relation_loss(logits, labels, allowed, 0.3), expected)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
