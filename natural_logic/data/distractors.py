"""Negation distractors: natural pairs with one or both sentences negated.

Among the manufactured pairs the number of negated sentences alone would separate
negation (one side), cover (both) and alternation (none). The distractors break
that shortcut with valid derivations from a natural pair (A, B) in relation r:

    (not-A, not-B)   of an equivalence           equivalence
    (not-B, not-A)   of a forward entailment     forward (contraposition)
    (not-A, B)       of an independence          independence
    (not-A, not-B)   of an independence          independence

A base pair with a label set maps every member (NEGATE_FIRST, NEGATE_BOTH,
CONTRAPOSE), and every other label of the base (forced label, LLM answer, human set)
is mapped the same way.
"""
from __future__ import annotations

import random
from typing import Optional

from ..relations import (ALTERNATION, CONVERSE, COVER, EQUIVALENCE, FORWARD, INDEPENDENCE,
                         NEGATION, REVERSE)
from .lexicon import Lexicon
from .pair import Pair, derived_labels, projected
from .sentences import is_proposition, negate
from .text import one_sentence


NEGATE_FIRST = {EQUIVALENCE: NEGATION, FORWARD: COVER, REVERSE: ALTERNATION,
                NEGATION: EQUIVALENCE, ALTERNATION: REVERSE, COVER: FORWARD,
                INDEPENDENCE: INDEPENDENCE}


NEGATE_BOTH = {EQUIVALENCE: EQUIVALENCE, FORWARD: REVERSE, REVERSE: FORWARD,
               NEGATION: NEGATION, ALTERNATION: COVER, COVER: ALTERNATION,
               INDEPENDENCE: INDEPENDENCE}


CONTRAPOSE = {r: CONVERSE[NEGATE_BOTH[r]] for r in NEGATE_BOTH}



def negation_distractors(pairs: list[Pair], lex: Lexicon, rng: random.Random,
                         per_class: int, definite_only: bool = False) -> list[Pair]:
    """The distractors of the module docstring, from base pairs that are natural
    (no generated row is negated again) and single sentences. A base pair is
    chosen by its forced label, so the LLM labels change the derived labels but
    not which pairs are negated."""
    out: list[Pair] = []
    by_rel: dict[int, list[Pair]] = {}
    for p in pairs:
        if p.source.startswith(("manuf-", "distract-", "modif-",
                                 "paws-neg", "paws-swap")):
            continue
        if not (is_proposition(p.a) and is_proposition(p.b)):
            continue
        if definite_only and p.rel_set:
            continue
        if not (one_sentence(p.a) and one_sentence(p.b)):
            continue
        by_rel.setdefault(p.rel if p.group_rel is None else p.group_rel, []).append(p)
    for group in by_rel.values():
        rng.shuffle(group)

    def neg(text: str) -> Optional[str]:
        got, _ = negate(text, lex, rng)
        return got if got and got.strip().lower() != text.strip().lower() else None

    def distinct(x: Optional[str], y: Optional[str]) -> bool:
        return bool(x) and bool(y) and x.strip().lower() != y.strip().lower()

    # double negation preserves equivalence
    for p in by_rel.get(EQUIVALENCE, [])[: per_class]:
        na, nb = neg(p.a), neg(p.b)
        if distinct(na, nb):
            rel, rel_set = projected(p, NEGATE_BOTH)
            out.append(Pair(na, nb, rel, source=f"distract-eq/{lex.name}",
                            weight=p.weight, rel_set=rel_set, base=(p.a, p.b),
                            **derived_labels(p, NEGATE_BOTH.get)))

    # contraposition: A entails B  =>  not-B entails not-A
    for p in by_rel.get(FORWARD, [])[: per_class]:
        na, nb = neg(p.a), neg(p.b)
        if distinct(na, nb):
            rel, rel_set = projected(p, CONTRAPOSE)
            out.append(Pair(nb, na, rel, source=f"distract-contra/{lex.name}",
                            weight=p.weight, rel_set=rel_set, base=(p.a, p.b),
                            **derived_labels(p, CONTRAPOSE.get)))

    # negating either or both halves of an unrelated pair leaves it unrelated
    independents = by_rel.get(INDEPENDENCE, [])
    for i, p in enumerate(independents[: per_class * 2]):
        na = neg(p.a)
        if not na:
            continue
        if i % 2 == 0:
            rel, rel_set = projected(p, NEGATE_FIRST)
            out.append(Pair(na, p.b, rel, source=f"distract-ind1/{lex.name}",
                            weight=p.weight, rel_set=rel_set, base=(p.a, p.b),
                            **derived_labels(p, NEGATE_FIRST.get)))
        else:
            nb = neg(p.b)
            if nb:
                rel, rel_set = projected(p, NEGATE_BOTH)
                out.append(Pair(na, nb, rel, source=f"distract-ind2/{lex.name}",
                                weight=p.weight, rel_set=rel_set, base=(p.a, p.b),
                            **derived_labels(p, NEGATE_BOTH.get)))
    return out

