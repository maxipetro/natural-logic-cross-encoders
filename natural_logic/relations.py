"""The seven relations of natural logic (MacCartney and Manning 2009).

Read the two sentences of a pair as sets of possible worlds, x for A and y for B,
in a universe U. The seven relations partition all pairs of sets that are neither
empty nor U:

    equivalence    x = y
    forward        x is a proper subset of y        A entails B, not conversely
    reverse        x is a proper superset of y      B entails A, not conversely
    negation       disjoint and together U          exactly one is true
    alternation    disjoint, not together U         not both true, maybe both false
    cover          not disjoint, together U         not both false, maybe both true
    independence   every other case

Each relation is fixed by four primitives (its signature):

    fwd   x is a subset of y      (A entails B)
    rev   y is a subset of x      (B entails A)
    exc   x and y are disjoint    (A and B exclude each other)
    exh   x and y together are U  (A and B exhaust the possibilities)

The order of RELATIONS is the label index everywhere (0..6).
"""
from __future__ import annotations

RELATIONS = ("equivalence", "forward", "reverse", "negation",
             "alternation", "cover", "independence")
EQUIVALENCE, FORWARD, REVERSE, NEGATION, ALTERNATION, COVER, INDEPENDENCE = range(7)
NUM_RELATIONS = len(RELATIONS)

PRIMITIVES = ("fwd", "rev", "exc", "exh")
# SIGNATURE[r] = (fwd, rev, exc, exh) of relation r
SIGNATURE = (
    (1, 1, 0, 0),   # equivalence
    (1, 0, 0, 0),   # forward
    (0, 1, 0, 0),   # reverse
    (0, 0, 1, 1),   # negation
    (0, 0, 1, 0),   # alternation
    (0, 0, 0, 1),   # cover
    (0, 0, 0, 0),   # independence
)

# The relation between (B, A) when (A, B) stands in r: only the two directions swap.
CONVERSE = (EQUIVALENCE, REVERSE, FORWARD, NEGATION, ALTERNATION, COVER, INDEPENDENCE)


def index(name: str) -> int:
    return RELATIONS.index(name)


def converse_name(name: str) -> str:
    return RELATIONS[CONVERSE[index(name)]]


def converse_names(names) -> list[str]:
    """A set of relation names mapped through the converse, in relation order."""
    return sorted({converse_name(n) for n in names}, key=index)
