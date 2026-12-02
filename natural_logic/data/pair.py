"""A pair of the corpus while it is built, and the labels of derived pairs."""
from __future__ import annotations

from typing import NamedTuple, Optional

from ..relations import CONVERSE, RELATIONS


class Pair(NamedTuple):
    a: str
    b: str
    rel: int
    source: str = "general"
    weight: float = 1.0
    rel_set: tuple = ()                   # the label set when it has several members
    group_rel: Optional[int] = None       # the forced label (natural pairs); it decides
                                          # which generator a base pair feeds
    base: tuple = ()                      # (a, b) of the natural pair a row derives from
    label_source: Optional[str] = None    # who decided the label (None: a generator's rule)
    human: Optional[str] = None           # the source's own verdict
    llm: Optional[str] = None             # the LLM's answer
    swapped: bool = False                 # (b, a) of the source pair
    human_set: tuple = ()                 # the relations the human verdict allows
    set_kind: Optional[str] = None        # entail / contra / neutral / mrpc
    llm_verdict: Optional[str] = None     # inside / unsure / the outside answer;
                                          # a derived row carries its base's

    def converse(self) -> "Pair":
        # `human` is a verdict on the source's order and stays as it is;
        # `llm` is a relation and is mapped like the label.
        llm = (RELATIONS[CONVERSE[RELATIONS.index(self.llm)]] if self.llm in RELATIONS
               else self.llm)
        # `group_rel` (the forced label) is a relation too: mapped like the
        # label. Only the dev / test converse copies use this, after generation.
        group = None if self.group_rel is None else CONVERSE[self.group_rel]
        return Pair(self.b, self.a, CONVERSE[self.rel], self.source, self.weight,
                    tuple(sorted(CONVERSE[r] for r in self.rel_set)),
                    group, self.base, self.label_source, self.human, llm,
                    not self.swapped,
                    tuple(sorted(CONVERSE[r] for r in self.human_set)),
                    self.set_kind, self.llm_verdict)


# ===========================================================================
# TEXT NORMALISATION
# ===========================================================================


def projected(p: Pair, table: dict) -> tuple[int, tuple]:
    """(label, label set) of a pair derived from p by `table`. A set-valued
    base row (an NLI verdict) keeps its uncertainty: its whole set is projected,
    so a neutral pair, which may really be REVERSE, does not become a confident
    INDEPENDENCE row once one side is negated. A single-label base row gives a
    single label."""
    rel = table[p.rel]
    if not p.rel_set:
        return rel, ()
    rel_set = tuple(sorted({table[r] for r in p.rel_set}))
    return rel, (rel_set if len(rel_set) > 1 else ())


def derived_labels(base: Pair, g) -> dict:
    """The forced label, LLM answer and human set of a row derived from
    `base`, each mapped through the operation g (relation -> relation, or None
    where the operation's effect is undetermined). The label and label set are
    mapped by the callers (projected, the modifier composition)."""
    # A definite natural base (a PAWS paraphrase, SICK's two directions) has no
    # separate forced label: its forced label is its label. A generated base (no
    # label_source) derives nothing.
    base_forced = (base.group_rel if base.group_rel is not None
                   else base.rel if base.label_source else None)
    forced = g(base_forced) if base_forced is not None else None
    llm = None
    if base.llm in RELATIONS:
        mapped = g(RELATIONS.index(base.llm))
        llm = RELATIONS[mapped] if mapped is not None else None
    human = [g(r) for r in base.human_set]
    human_set = () if None in human else tuple(sorted(set(human)))
    # the set kind and the LLM's verdict are the base's, unmapped: the
    # load-time label policy decides on them for the base and all it derives
    return {"group_rel": forced, "llm": llm, "human_set": human_set,
            "set_kind": base.set_kind, "llm_verdict": base.llm_verdict}

