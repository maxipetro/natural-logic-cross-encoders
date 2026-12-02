"""Examples and batches: what training and evaluation feed the models."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import torch

from ..data.label_policy import Reading, resolve
from ..jsonl import iter_jsonl
from ..relations import CONVERSE, NUM_RELATIONS, SIGNATURE, index


@dataclass(frozen=True)
class Example:
    a: str
    b: str
    label: int
    allowed: tuple[int, ...]      # the label set; (label,) for a definite row
    source: str = ""

    def converse(self) -> "Example":
        return Example(self.b, self.a, CONVERSE[self.label],
                       tuple(sorted(CONVERSE[r] for r in self.allowed)), self.source)


def load_examples(path, rd: Optional[Reading] = None, *, hard_labels: bool = False,
                  original_order: bool = False) -> list[Example]:
    """The rows of a corpus file under a reading (None: as written). Hard labels
    drop the label sets; `original_order` leaves out the (b, a) copies of dev and
    test pairs."""
    out = []
    for row in iter_jsonl(path):
        if original_order and row.get("swapped"):
            continue
        got = resolve(row, rd) if rd is not None else \
            (row["relation"], row.get("relation_set") or [row["relation"]])
        if got is None:
            continue
        label, members = got
        allowed = (index(label),) if hard_labels else tuple(sorted(index(m) for m in members))
        out.append(Example(row["a"], row["b"], index(label), allowed, row.get("source", "")))
    return out


def primitive_targets(allowed: tuple[int, ...]) -> list[int]:
    """The primitives every member of the label set agrees on; -1 where they differ."""
    columns = zip(*(SIGNATURE[r] for r in allowed))
    return [col[0] if len(set(col)) == 1 else -1 for col in columns]


class SwapDataset(torch.utils.data.Dataset):
    """Training examples, each swapped to its converse with probability 1/2."""

    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        return ex.converse() if random.random() < 0.5 else ex


class Collator:
    """Tokenises a batch of examples, jointly as (A, B), or for the bi-encoder each
    sentence on its own as a (B, 2, L) batch."""

    def __init__(self, tokenizer, max_length: int, *, separate: bool = False):
        self.tokenizer, self.max_length, self.separate = tokenizer, max_length, separate

    def __call__(self, batch: list[Example]) -> dict:
        tok = lambda *texts: self.tokenizer(*texts, truncation=True, max_length=self.max_length,
                                            padding=True, return_tensors="pt")
        if self.separate:
            n = len(batch)
            enc = tok([ex.a for ex in batch] + [ex.b for ex in batch])
            inputs = {k: v.view(2, n, -1).transpose(0, 1).contiguous() for k, v in enc.items()}
        else:
            inputs = dict(tok([ex.a for ex in batch], [ex.b for ex in batch]))
        allowed = torch.zeros(len(batch), NUM_RELATIONS)
        for i, ex in enumerate(batch):
            allowed[i, list(ex.allowed)] = 1.0
        return {"inputs": inputs,
                "label": torch.tensor([ex.label for ex in batch]),
                "allowed": allowed,
                "primitive_targets": torch.tensor([primitive_targets(ex.allowed) for ex in batch])}


def balanced_sampler(examples: list[Example]) -> torch.utils.data.WeightedRandomSampler:
    """Draws len(examples) rows per epoch with every relation equally likely. A
    relation's count includes its converse's, since every row is swapped half the
    time."""
    counts = [0] * NUM_RELATIONS
    for ex in examples:
        counts[ex.label] += 1
    seen = [counts[r] + counts[CONVERSE[r]] for r in range(NUM_RELATIONS)]
    present = sum(1 for n in seen if n > 0)
    weights = [1.0 / present / seen[ex.label] for ex in examples]
    return torch.utils.data.WeightedRandomSampler(weights, num_samples=len(examples),
                                                  replacement=True)


def subsample(examples: list[Example], max_n: int, seed: int) -> list[Example]:
    """At most max_n examples, each relation keeping its share (dev selection)."""
    if len(examples) <= max_n:
        return list(examples)
    rng = random.Random(seed)
    by_class: dict[int, list[Example]] = {}
    for ex in examples:
        by_class.setdefault(ex.label, []).append(ex)
    for group in by_class.values():
        group.sort(key=lambda e: (e.a, e.b))
        rng.shuffle(group)
    classes = sorted(by_class)
    total = len(examples)
    taken = {c: min(int(max_n * len(by_class[c]) / total), len(by_class[c])) for c in classes}
    i = 0
    while sum(taken.values()) < max_n:
        c = classes[i % len(classes)]
        if taken[c] < len(by_class[c]):
            taken[c] += 1
        i += 1
    out = [ex for c in classes for ex in by_class[c][:taken[c]]]
    rng.shuffle(out)
    return out
