"""PAWS-Wiki: paraphrases and argument swaps.

A paraphrase (label 1) is an equivalence. A non-paraphrase (label 0) is kept only
when it is an argument swap: two named entities trade places around an asymmetric
predicate and nothing else changes ("Ashley is a dancer from Los Angeles who grew
up in Arizona" / "... from Arizona who grew up in Los Angeles"), which is an
alternation. Every other non-paraphrase is dropped.
"""
from __future__ import annotations

import csv
import difflib
import re
from pathlib import Path
from typing import Optional

from ..relations import ALTERNATION, COVER, EQUIVALENCE, FORWARD, INDEPENDENCE, NEGATION, REVERSE
from .pair import Pair
from .sentences import FRAME_LOWERABLE, is_proposition


_PAWS_TOKEN = re.compile(r"[\w'’.-]+")


_PAWS_ENTITY = re.compile(r"^(?:[A-Z][\w'’.-]*|\d[\d.,:-]*)$")


_SYMMETRIC_CUES = {"married", "marry", "marries", "beside", "alongside", "next",
                   "together", "between", "met", "meets", "partnered", "versus",
                   "vs", "both", "tied", "drew", "sibling", "siblings",
                   "cousins", "neighbours", "neighbors", "near", "adjacent",
                   "bordering", "borders", "twinned", "collaborated", "duet"}


_LIST_GLUE = {"in", "of", "the", "and", "at", "on", "a", "an", "or", "&", "-", "--"}


def _mask_entities(text: str) -> tuple[list[str], list[str]]:
    toks = _PAWS_TOKEN.findall(text)
    masked, entities = [], []
    for i, t in enumerate(toks):
        is_entity = bool(_PAWS_ENTITY.match(t)) and not (
            i == 0 and t.lower() in FRAME_LOWERABLE)
        if is_entity:
            entities.append(t.lower())
            if not masked or masked[-1] != "<e>":
                masked.append("<e>")
        else:
            masked.append(t.lower())
    return masked, entities


def looks_like_asymmetric_swap(a: str, b: str, max_edits: int = 2) -> bool:
    """A PAWS negative is ALTERNATION only when two entities trade places around
    an asymmetric predicate and nothing else changes.

    - the same entities, in a different order
    - the sentence frame with entities masked differs by at most `max_edits`
      tokens (a changed frame is a reordering paraphrase: "Chittagong Division,
      Bangladesh in the Chittagong District" / "the Chittagong District in
      Chittagong Division, Bangladesh")
    - no symmetric predicate ("Leyendecker is buried beside ... brother Frank"
      swapped is still true)
    - neither side is a question
    """
    if not (is_proposition(a) and is_proposition(b)):
        return False
    ma, ea = _mask_entities(a)
    mb, eb = _mask_entities(b)
    if len(set(ea)) < 2 or sorted(ea) != sorted(eb) or ea == eb:
        return False
    if _SYMMETRIC_CUES & (set(ma) | set(mb)):
        return False
    sm = difflib.SequenceMatcher(a=ma, b=mb, autojunk=False)
    edits = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes()
                if tag != "equal")
    if edits > max_edits:
        return False
    # The swapped entities must be linked by a predicate, not merely listed:
    # "its branch in Myanmar in Yangon" / "in Yangon, Myanmar" reorders two
    # entities separated by nothing but `in`, and is a paraphrase.
    toks = _PAWS_TOKEN.findall(a)
    pos: dict[str, int] = {}
    for i, t in enumerate(toks):
        if t.lower() in ea:
            pos.setdefault(t.lower(), i)
    order_b = {e: i for i, e in reversed(list(enumerate(eb)))}
    for x in pos:
        for y in pos:
            if pos[x] < pos[y] and order_b.get(x, 0) > order_b.get(y, 0):
                between = [t.lower() for t in toks[pos[x] + 1:pos[y]]
                           if not _PAWS_ENTITY.match(t)]
                if any(t not in _LIST_GLUE for t in between):
                    return True
    return False


def _clean(text: str) -> str:
    text = text.strip()
    if text.startswith("b'") or text.startswith('b"'):
        text = text[2:-1]
    return text.replace("\\'", "'").strip()


# What a PAWS non-paraphrase allows: anything but equivalence.
NON_PARAPHRASE = (FORWARD, REVERSE, NEGATION, ALTERNATION, COVER, INDEPENDENCE)


def from_paws_tsv(path: Path, limit: Optional[int] = None, *,
                  negative_ratio: float = 1.0, negative_weight: float = 0.35) -> list[Pair]:
    """PAWS-Wiki (id, sentence1, sentence2, label): the paraphrases as equivalences,
    the argument swaps among the non-paraphrases as alternations, the latter capped
    at `negative_ratio` times the paraphrases and weighted `negative_weight` (the
    PAWS label judges paraphrase, not a natural-logic relation). `limit` caps the
    pairs read."""
    positives, negatives = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            label = row.get("label", "").strip()
            s1, s2 = _clean(row["sentence1"]), _clean(row["sentence2"])
            if not s1 or not s2:
                continue
            if label == "1":
                positives.append(Pair(s1, s2, EQUIVALENCE, source="paws",
                                      label_source="human", human="paraphrase",
                                      human_set=(EQUIVALENCE,)))
            elif label == "0" and looks_like_asymmetric_swap(s1, s2):
                negatives.append(Pair(s1, s2, ALTERNATION, source="paws-swap",
                                      weight=negative_weight, label_source="rule",
                                      human="non-paraphrase", human_set=NON_PARAPHRASE))
            if limit and len(positives) + len(negatives) >= limit:
                break
    print(f"  PAWS {path.name}: {len(positives)} paraphrases, {len(negatives)} argument swaps")
    return positives + negatives[:int(len(positives) * negative_ratio)]
