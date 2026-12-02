"""How a corpus row is read: its label and label set under a label policy.

A natural pair whose human annotation allows several relations (an NLI
entailment is an equivalence or a forward entailment) carries, besides the label
written in the file, everything the readings below need:

    human_set    the relations the human verdict allows
    forced       the forced label, the default member of the human set
    llm          the LLM's answer (mapped like the label for swapped and derived rows)
    set_kind     entail / contra / neutral / mrpc: the kind of the human set
    llm_verdict  the LLM's verdict on the natural pair: "inside" (an answer inside the
                 human set), "unsure", or the outside answer

A row derived from a natural pair (distractors, modifier cross rows) carries its
base's set_kind and llm_verdict, so it is read like its base: a dropped base drops
the rows derived from it. Rows without a set_kind (definite and rule rows) are read
as written.

An answer inside the human set is the label, with the human set as the label set.
The readings differ in what an answer outside the set does:

    replace   the LLM's answer becomes the label and the set shrinks to it
    crowd     the forced label with the human set (MRPC: as replace)
    drop      the row is left out (MRPC: as replace)
    union     the LLM's answer, with the human set plus that answer

MRPC's paraphrase set {equivalence, forward, reverse} is too narrow when a pair adds
details on both sides, so under crowd and drop an outside answer on an MRPC pair
replaces the set. An `unsure` answer drops the row. The training readings are
replace, crowd and drop; `forced=True` (the treatment Forced) then trains every
loaded row on its forced label. The test readings are:

    agree     only the pairs where the crowd and the LLM agree (inside answers)
    all       every pair with its crowd verdict (forced label, human set), unsure too
    union     the set-aware reading of the whole test split
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..relations import index


@dataclass(frozen=True)
class Reading:
    outside: str            # replace / crowd / drop / union
    mrpc_outside: str       # the same, for MRPC pairs
    keep_unsure: bool = False
    forced: bool = False    # every loaded row takes its forced label


READINGS = {
    "replace": Reading("replace", "replace"),
    "crowd": Reading("crowd", "replace"),
    "drop": Reading("drop", "replace"),
    "agree": Reading("drop", "drop"),
    "all": Reading("crowd", "crowd", keep_unsure=True, forced=True),
    "union": Reading("union", "union"),
}
POLICIES = ("replace", "crowd", "drop")


def reading(name: str, *, forced: bool = False) -> Reading:
    r = READINGS[name]
    return Reading(r.outside, r.mrpc_outside, r.keep_unsure, forced or r.forced)


def resolve(row: dict, rd: Reading) -> Optional[tuple[str, list[str]]]:
    """(label, label set) of a row under a reading, or None to leave the row out."""
    kind, forced = row.get("set_kind"), row.get("forced")
    if kind is None or forced is None:
        # a definite or rule row, a derived row whose forced label the derivation
        # leaves undetermined, or a row of another dataset: read as written
        return row["relation"], row.get("relation_set") or [row["relation"]]
    human, llm, verdict = row["human_set"], row["llm"], row["llm_verdict"]
    if verdict == "unsure":
        out = (forced, human) if rd.keep_unsure else None
    elif verdict == "inside":
        out = (llm, human)
    else:   # an answer outside the human set
        policy = rd.mrpc_outside if kind == "mrpc" else rd.outside
        if policy == "drop":
            out = None
        elif policy == "crowd":
            out = (forced, human)
        elif llm is None:   # the derivation left the LLM's label undetermined
            out = None
        elif policy == "replace":
            out = (llm, [llm])
        else:
            out = (llm, sorted(set(human) | {llm}, key=index))
    if out is not None and rd.forced:
        out = (forced, human)
    return out

