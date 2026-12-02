"""Modifier and quantifier insertion, with labels composed through the join.

The construction of SICCK (Akoju et al. 2023), with the labels derived instead of
annotated: every edit of a sentence s induces a known relation between s and the
edited sentence m(s), and chains of edits compose through MacCartney's join.

    a -> some, at least one              equivalence
    a -> every, each, exactly one        reverse
    a -> no                              negation
    a -> not every                       cover
    a -> all but one                     independence
    insert an adjective or adverb        reverse (upward), forward (downward context)
    replace a noun by a hypernym         forward (upward), reverse (downward context)
    negate the verb with not / never     negation / alternation

Two families of rows: a sentence against an edited copy of itself (single rows),
and two edited sentences of a SICK pair whose label is known (cross rows, labelled
conv(rho_A) join r join rho_B).

Assumptions. Existential import: "every N V" entails "a N V". The scene reading: the
two sentences of a pair describe one scene, so a subject both share is the same
individual ("a man is sitting" / "a man is not sitting" is a negation). An explicit
quantifier speaks about all individuals, so a cross row never composes a quantifier
edit with an exclusion that only holds in the scene. Adjectives and manner adverbs
are intersective (the lexicon keeps only such fillers). Determiners are replaced on
the subject only.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, NamedTuple, Optional

from ..relations import (ALTERNATION, CONVERSE, COVER, EQUIVALENCE, FORWARD, INDEPENDENCE,
                         NEGATION, RELATIONS, REVERSE)
from .lexicon import Lexicon
from .pair import Pair, derived_labels


# ===========================================================================
# MacCartney's join table
# ===========================================================================
# JOIN[r][s] is the relation that holds between A and C given A r B and B s C,
# or None when the composition is uninformative (every relation remains
# possible, so no row may be emitted). Read off MacCartney 2009, table 5.3.
#
#          =     <     >     ^     |     u     #        (u = cover)
_J = [
    [0,    1,    2,    3,    4,    5,    6],     # =  equivalence
    [1,    1,    None, 4,    4,    None, None],  # <  forward
    [2,    None, 2,    5,    None, 5,    None],  # >  reverse
    [3,    5,    4,    0,    2,    1,    None],  # ^  negation
    [4,    None, 4,    1,    None, 1,    None],  # |  alternation
    [5,    5,    None, 2,    2,    None, None],  # u  cover
    [6,    None, None, None, None, None, None],  # #  independence
]


def join(first: Optional[int], second: Optional[int]) -> Optional[int]:
    """Compose two relations. None propagates: an uninformative step poisons
    the whole chain, which is the correct behaviour - the pair must be dropped
    rather than guessed at."""
    if first is None or second is None:
        return None
    return _J[first][second]


# ===========================================================================
# SURFACE ANALYSIS
# ===========================================================================
AUX_WORDS = {"is", "are", "was", "were"}


INDEFINITE = {"a", "an", "some"}


DEFINITE = {"the", "this", "that"}


UNIVERSAL = {"every", "each", "all"}


NEGATIVE_DET = {"no", "neither"}


NUMERALS = {"two", "three", "four", "five", "several", "many", "few"}


ALL_DETS = INDEFINITE | DEFINITE | UNIVERSAL | NEGATIVE_DET | NUMERALS


NEGATION_CUES = {"no", "not", "n't", "nobody", "none", "nothing", "never",
                 "neither", "nor", "cannot", "without", "isn't", "aren't",
                 "wasn't", "weren't"}


UP, DOWN = +1, -1


class Analysis(NamedTuple):
    """Where a modifier may be inserted, and with what polarity.

    `tokens` is a tuple, not a list, because Analysis objects are cached and
    shared: every caller copies before mutating, and an immutable field makes
    that a guarantee rather than a convention.
    """
    tokens: tuple
    subject_det: int          # index of the subject determiner (always 0 here)
    aux: int                  # index of the auxiliary
    object_det: Optional[int]  # index of the object determiner, if any
    subject_polarity: int
    vp_polarity: int          # also the object polarity: objects sit in the VP
    negated: bool


_TOKEN = re.compile(r"[\w'’-]+|[^\w\s]")


def tokenise(sentence: str) -> list[str]:
    return _TOKEN.findall(sentence)


def detokenise(tokens: list[str]) -> str:
    out = ""
    for token in tokens:
        if out and not re.match(r"^[,.;:!?'’)\]]", token) and not out.endswith("("):
            out += " "
        out += token
    return fix_articles(out)


_VOWELISH = re.compile(r"^(?:[aeiou]|h(?:onest|our|eir))", re.I)


def fix_articles(text: str) -> str:
    """Repair indefinite articles after an edit.

    Two jobs. First, collapse a doubled article: several SICCK modifiers carry
    their own article ("an abnormal", "an elegant"), so inserting one after an
    existing determiner gives "a an abnormal baseball", and inserting twice
    gives "an an abnormal". Second, fix agreement, because inserting a modifier
    after the determiner changes which article is correct - SICCK's own release
    contains "an good empty pool" and "a irregular poet".
    """
    text = re.sub(r"\b(an?)\s+(an?)\b", r"\2", text, flags=re.I)

    def repl(match):
        article, gap, word = match.group(1), match.group(2), match.group(3)
        want_an = bool(_VOWELISH.match(word)) and not re.match(r"^(?:uni|use|one|eu)", word, re.I)
        fixed = "an" if want_an else "a"
        if article[0].isupper():
            fixed = fixed.capitalize()
        return fixed + gap + word

    return re.sub(r"\b(an?)(\s+)(\w+)", repl, text, flags=re.I)


# Shapes analyse() refuses.
_SUBORDINATORS = {"who", "whom", "whose", "which", "that", "where", "when",
                  "while", "because", "although", "though", "if", "unless",
                  "since", "than", "whether", "whereas", "until"}


_NON_MONOTONE_WORDS = {"most", "least", "best", "worst", "only", "first", "last",
                       "next", "second", "third", "fourth", "fifth", "top",
                       "almost", "nearly", "exactly"}


_SUPERLATIVE = re.compile(r"^[a-z]{3,}est$")


_EST_NOT_SUPERLATIVE = {
    "west", "forest", "interest", "rest", "test", "chest", "nest", "vest",
    "guest", "quest", "request", "contest", "protest", "honest", "modest",
    "earnest", "harvest", "suggest", "digest", "invest", "arrest", "crest",
    "pest", "zest", "jest", "unrest", "conquest", "manifest", "priest",
    "attest", "detest", "infest", "wrest", "northwest", "southwest", "midwest",
    "everest", "bequest", "inquest", "tempest", "dishonest",
}


@lru_cache(maxsize=200_000)
def analyse(sentence: str) -> Optional[Analysis]:
    """Return an Analysis for simple subject-aux-participle captions, else None.

    Deliberately narrow. SICK and SICCK sentences are uniform enough that a
    regex handles them; MNLI and PAWS sentences are not, and a wrong parse there
    would produce a confidently mislabelled pair rather than a missing one. Any
    sentence that does not fit the shape is skipped, which is the safe failure.

    Also refused, because the monotonicity bookkeeping below is wrong for them:
      - subordinate or relative clauses ("because it is popular": the first
        auxiliary belonged to the embedded clause)
      - commas, brackets and quotes (appositives, lists, PAWS tokenisation)
      - superlatives, `only`, ordinals ("the top in the underactive world",
        "the only interesting faulty person": non-monotone positions)
      - a negation cue anywhere except `not`/`never` directly after the
        auxiliary or `no`/`neither` as the subject determiner.
    """
    tokens = tokenise(sentence)
    if not (4 <= len(tokens) <= 22):
        return None
    if any(t in {".", ";", ":", "!", "?"} for t in tokens[:-1]):
        return None          # more than one clause; scope is not local
    if any(t in {",", "(", ")", '"', "`", "''", "``", "[", "]"} for t in tokens):
        return None
    lowered = [t.lower() for t in tokens]
    if any(t in _SUBORDINATORS for t in lowered[1:]):
        return None
    if any(t in _NON_MONOTONE_WORDS or
           (_SUPERLATIVE.match(t) and t not in _EST_NOT_SUPERLATIVE)
           for t in lowered):
        return None

    first = lowered[0]
    if first not in ALL_DETS:
        return None

    aux = next((i for i, t in enumerate(lowered) if t in AUX_WORDS), None)
    if aux is None or aux < 1 or aux == len(tokens) - 1:
        return None
    if any(t in AUX_WORDS for t in lowered[aux + 1:]):
        return None          # second clause

    for i, t in enumerate(lowered):
        if t not in NEGATION_CUES:
            continue
        if i == 0 and first in NEGATIVE_DET:
            continue
        if i == aux + 1 and t in ("not", "never"):
            continue
        return None

    vp_negated = lowered[aux + 1] in ("not", "never")
    subject_negated = first in NEGATIVE_DET

    if first in NEGATIVE_DET:
        subject_polarity, vp_polarity = DOWN, DOWN
    elif first in UNIVERSAL:
        subject_polarity, vp_polarity = DOWN, UP
    else:
        subject_polarity, vp_polarity = UP, UP

    if vp_negated:
        vp_polarity = -vp_polarity

    # Object determiner: the last a/an/the after the auxiliary. Anything more
    # ambitious needs a parser, and a wrong guess writes a bad label.
    object_det = None
    for i in range(len(tokens) - 1, aux, -1):
        if lowered[i] in (INDEFINITE | DEFINITE) and i < len(tokens) - 1:
            object_det = i
            break

    return Analysis(tuple(tokens), 0, aux, object_det, subject_polarity,
                    vp_polarity, subject_negated or vp_negated)


def is_simple(sentence: str) -> bool:
    return analyse(sentence) is not None


# ===========================================================================
# OPERATIONS
# ===========================================================================
@dataclass
class Operation:
    """One edit, the relation it induces between the original and the result,
    and a tag recorded in the row's `source` field so any label can be traced
    back to the primitive that produced it."""
    text: str
    relation: int
    tag: str
    # The edit changed the subject noun phrase (adjective or hypernym there).
    # sample_chain never combines such an edit with `not` / `never`: under
    # the scene reading "two dogs are playing" / "two dangerous dogs are not
    # playing" are about the same dogs (ALTERNATION), while the composition
    # treats the edited subject as a narrower set and says COVER.
    subject: bool = False


# Relation between `a/some N VP` and `Q N VP`, under existential import.
#
#   some        same truth conditions as the bare indefinite      EQUIVALENCE
#   every       entails the indefinite, not conversely            REVERSE
#   exactly one entails the indefinite, not conversely            REVERSE
#   no          the exact contradictory                           NEGATION
#   not every   cannot both be false (that needs an empty         COVER
#               restrictor), can both be true
#   all but one may be satisfied by the empty set when |N| = 1,   INDEPENDENCE
#               so neither direction holds
QUANTIFIER_TABLE: list[tuple[str, int]] = [
    ("some", EQUIVALENCE),
    ("at least one", EQUIVALENCE),
    ("every", REVERSE),
    ("each", REVERSE),
    ("every one of the", REVERSE),
    ("exactly one", REVERSE),
    ("no", NEGATION),
    ("not every", COVER),
    ("all but one", INDEPENDENCE),
]


# Quantifiers that need a plural head. "every one of the man" is not English.
_PLURAL_QUANTIFIERS = {"every one of the", "all but one"}


def _is_plural_head(tokens: list[str], det: int, aux: int) -> bool:
    """Read off the auxiliary: "children are" is plural although "children"
    does not end in -s."""
    if aux - det < 2:
        return False
    return tokens[aux].lower() in ("are", "were")


# Words that end the subject's head noun phrase: "a man [in a cap]", "a dog
# [chasing a ball]". The head is the word before the first of them.
_POSTMODIFIER_START = {"with", "in", "on", "at", "of", "by", "near", "from",
                       "under", "behind", "beside", "inside", "outside", "into",
                       "through", "across", "along", "around", "against",
                       "wearing", "holding", "carrying", "dressed", "and", "or"}


def subject_head(an: "Analysis") -> int:
    """Index of the subject's head noun: before the first postmodifier, else
    directly before the auxiliary, so that an inserted adjective never lands
    inside the postmodifier ("a white bird with a yellow careful beak")."""
    lowered = [t.lower() for t in an.tokens]
    for i in range(1, an.aux):
        if lowered[i] in _POSTMODIFIER_START or (i > 1 and lowered[i].endswith("ing")):
            return i - 1
    return an.aux - 1


# Subject heads that can be tired, proud or hungry. Any other noun, and every
# object position, takes only the adjectives in ANY_NOUN_ADJECTIVES: "the
# hungry ceiling" and "a proud stack of blocks" came from inserting a
# person's adjective into an object.
ANIMATE_NOUNS = {
    "man", "men", "woman", "women", "person", "people", "boy", "boys", "girl",
    "girls", "child", "children", "kid", "kids", "baby", "babies", "toddler",
    "toddlers", "guy", "guys", "lady", "ladies", "gentleman", "player",
    "players", "surfer", "surfers", "biker", "bikers", "rider", "riders",
    "skier", "skiers", "skateboarder", "skateboarders", "dancer", "dancers",
    "singer", "singers", "musician", "musicians", "doctor", "chef", "cook",
    "athlete", "athletes", "swimmer", "swimmers", "climber", "hiker", "hikers",
    "cyclist", "cyclists", "runner", "runners", "worker", "workers", "soldier",
    "soldiers", "officer", "policeman", "teenager", "teenagers", "student",
    "students", "friend", "friends", "couple", "family", "crowd", "group",
    "team", "dog", "dogs", "puppy", "puppies", "cat", "cats", "kitten",
    "kittens", "horse", "horses", "bird", "birds", "animal", "animals", "cow",
    "cows", "sheep", "goat", "goats", "deer", "monkey", "monkeys", "elephant",
    "panda", "bear", "bears", "lion", "tiger", "duck", "ducks", "squirrel",
    "rabbit", "hamster", "ferret", "ferrets", "dolphin", "turtle", "snake",
    "camel", "camels", "pig", "pigs", "boxer", "boxers", "snowboarder",
    "snowboarders", "goalkeeper", "drummer", "guitarist", "pianist", "artist",
}


ANY_NOUN_ADJECTIVES = {
    "huge", "tiny", "beautiful", "expensive", "dirty", "clean", "wet", "dusty",
    "shiny", "fancy", "ugly", "strange", "unusual", "impressive", "enormous",
    "wonderful", "magnificent", "excellent", "nice", "famous", "dangerous",
    "mysterious", "noisy", "loud", "delightful",
}


# "A few men", "a couple of dogs": the article is part of a vague quantifier,
# so neither replacing it ("no few men") nor negating the verb is defined.
_VAGUE_AFTER_ARTICLE = {"few", "couple", "lot", "number", "bunch", "handful"}


# ... but not these, which describe things ("an expensive chimp").
THING_ADJECTIVES = {"expensive", "shiny", "fancy", "dusty"}


# Quantifiers that need a singular count noun.
_SINGULAR_QUANTIFIERS = {"every", "each", "exactly one", "not every", "at least one"}


def op_replace_determiner(sentence: str, quantifier: str, relation: int
                          ) -> Optional[Operation]:
    """Swap the subject determiner. Only from a bare indefinite, and only on a
    sentence that is not already negated: `no` inside the scope of another
    negation would make the composed label wrong."""
    an = analyse(sentence)
    if an is None or an.negated:
        return None
    if an.tokens[0].lower() not in INDEFINITE:
        return None
    if an.tokens[1].lower() in _VAGUE_AFTER_ARTICLE:
        return None
    # "a man and a woman are driving" -> "no man and a woman are driving": the
    # determiner binds only the first conjunct.
    if any(t.lower() in ("and", "or") for t in an.tokens[1:an.aux]):
        return None
    plural = _is_plural_head(an.tokens, 0, an.aux)
    if quantifier in _PLURAL_QUANTIFIERS and not plural:
        return None
    if quantifier in _SINGULAR_QUANTIFIERS and plural:
        return None          # "at least one boys are"
    if quantifier != "some" and \
            an.tokens[subject_head(an)].lower() in MASS_NOUNS | {"water", "oil", "food"}:
        return None          # "exactly one food is being fried"
    tokens = list(an.tokens)
    replacement = quantifier.split()
    if tokens[0][0].isupper():
        replacement[0] = replacement[0].capitalize()
    tokens[0:1] = replacement
    return Operation(detokenise(tokens), relation, f"quant:{quantifier.replace(' ', '_')}")


def op_insert_adjective(sentence: str, word: str, site: str) -> Optional[Operation]:
    """Intersective adjective after a determiner. The relation is REVERSE in an
    upward-monotone position and FORWARD in a downward-monotone one - which is
    the whole point of doing this rather than hard-coding REVERSE."""
    an = analyse(sentence)
    if an is None:
        return None
    if site == "subject":
        # Immediately before the head noun, not after the first token. The
        # determiner may be several words long once a quantifier has already
        # been applied, and inserting at position 1 gives "all quiet but one
        # child" instead of "all but one quiet child".
        index, polarity = subject_head(an), an.subject_polarity
        if index < 1:
            return None
    else:
        if an.object_det is None:
            return None
        index, polarity = an.object_det + 1, an.vp_polarity
    if an.tokens[index].lower() == word.lower() or \
            an.tokens[index - 1].lower() == word.lower():
        return None
    tokens = list(an.tokens)
    tokens.insert(index, word)
    relation = REVERSE if polarity == UP else FORWARD
    return Operation(detokenise(tokens), relation, f"adj:{site}:{word}",
                     subject=site == "subject")


def op_insert_adverb(sentence: str, word: str) -> Optional[Operation]:
    """Manner adverb directly before the main verb.

    On a negated sentence the adverb goes inside the negation ("the man is not
    quickly sitting"), so the printed sentence is the one whose relation is
    composed with the negated (downward) polarity.
    """
    an = analyse(sentence)
    if an is None:
        return None
    index = an.aux + 1
    if an.tokens[index].lower() in ("not", "never"):
        index += 1
    if index >= len(an.tokens):
        return None
    if not an.tokens[index].lower().endswith("ing") or an.tokens[index].lower() == "being":
        return None          # "is not quickly empty", "is violently being sliced"
    if an.tokens[index].lower() == word.lower() or \
            an.tokens[index - 1].lower() == word.lower():
        return None
    tokens = list(an.tokens)
    tokens.insert(index, word)
    relation = REVERSE if an.vp_polarity == UP else FORWARD
    return Operation(detokenise(tokens), relation, f"adv:{word}")


def op_negate_verb(sentence: str, cue: str = "not") -> Optional[Operation]:
    """Insert `not` or `never` after the auxiliary.

    Under the scene reading (module docstring) the subject refers to the same
    individual(s) in both sentences, whether it is definite or indefinite:

        the man is sitting   /  the man is not sitting    -> NEGATION
        a man is sitting     /  a man is not sitting      -> NEGATION
        two men are sitting  /  two men are not sitting   -> NEGATION

    For an indefinite subject this is the scene reading, which the lexical swaps
    and SICK use as well.

    Refused: vague plurals (several, many, few) and plural `some`, whose
    sentences naturally speak of different individuals ("some kids are
    playing" / "some kids are not playing" are both true in most scenes).

    `never` is stronger than `not`: "the man is never sitting" and "the man is
    sitting" cannot both be true but can both be false, so the pair is
    ALTERNATION, not NEGATION.
    """
    an = analyse(sentence)
    if an is None or an.negated:
        return None
    if any(t.lower() in ("and", "or", "but") for t in an.tokens[an.aux + 1:]):
        return None          # "is not playing the guitar and has the case open"
    first = an.tokens[0].lower()
    if first in ("several", "many", "few") or an.tokens[1].lower() in _VAGUE_AFTER_ARTICLE:
        return None
    if first == "some" and (_is_plural_head(an.tokens, 0, an.aux) or
                            an.tokens[subject_head(an)].lower() in MASS_NOUNS | {"water", "oil", "food"}):
        return None          # "some kids are (not) playing", "some water is never being drunk"
    if first in INDEFINITE or first in NUMERALS or first in DEFINITE:
        relation = NEGATION if cue == "not" else ALTERNATION
    else:
        return None          # universal / negative subject: scope is not local
    tokens = list(an.tokens)
    tokens.insert(an.aux + 1, cue)
    return Operation(detokenise(tokens), relation, f"vneg:{cue}")


def hypernym_index(pairs) -> dict:
    """specific -> [(specific, general)], built once per lexicon."""
    table: dict[str, list[tuple[str, str]]] = {}
    for specific, general in pairs:
        table.setdefault(specific.lower(), []).append((specific, general))
    return table


def candidates_for(sentence: str, table: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # dict.fromkeys keeps first-seen order; set order depends on PYTHONHASHSEED
    for word in dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z'-]*", sentence.lower())):
        hit = table.get(word)
        if hit:
            out.extend(hit)
    return out


# Hypernyms that are mass or plural-only nouns: "sitting in a chair" -> "sitting
# in a furniture" is not English, so they may not replace a noun that follows
# an article, a numeral or a singular quantifier.
MASS_NOUNS = {
    "furniture", "nourishment", "equipment", "baggage", "luggage", "makeup",
    "meat", "clothing", "paraphernalia", "laundry", "cattle", "personnel",
    "violence", "existence", "imagination", "emptiness", "consciousness",
    "exertion", "information", "music", "money", "bread", "jewelry",
    "jewellery", "machinery", "hair", "livestock", "poultry", "scenery",
    "garbage", "traffic", "evidence", "knowledge", "research", "food",
    "footwear", "headgear", "apparel", "ammunition", "munition", "weaponry",
    "cutlery", "crockery", "silverware", "hardware", "software", "merchandise",
    "attire", "clothes",
}


_COUNT_DETERMINERS = {"a", "an", "one", "each", "every", "another", "two",
                      "three", "four", "five", "several", "many", "few"}


# What may follow the replaced noun when it is the head of its phrase. Any other
# lowercase word makes it the first part of a compound: "a store window" ->
# "an outlet window", "a leaf blower" -> "a leaf device" was the head.
_AFTER_HEAD = {"is", "are", "was", "were", "and", "or", "but", "with", "in",
               "on", "at", "by", "for", "from", "of", "to", "into", "onto",
               "near", "under", "over", "behind", "beside", "next", "through",
               "across", "along", "around", "against", "outside", "inside",
               "that", "which", "who", "while", "as", "down", "up", "off",
               "out", "towards", "toward", "between", "among", "past", "full"}


def op_hypernym(sentence: str, pairs, rng: random.Random) -> Optional[Operation]:
    """Replace a noun with a one-step hypernym: guitar -> instrument.

    `pairs` is a candidate list already narrowed to words this sentence
    contains - see hypernym_index / candidates_for.

    In an upward-monotone position this weakens the sentence, so the original
    entails the result: FORWARD. In a downward-monotone one it strengthens:
    REVERSE. This is the only manufactured FORWARD route that inserts no
    negation cue at all, which is why it is here.
    """
    an = analyse(sentence)
    if an is None:
        return None
    candidates = list(pairs)
    rng.shuffle(candidates)
    lowered = [t.lower() for t in an.tokens]
    for specific, general in candidates:
        for index, token in enumerate(lowered):
            if token != specific or index == 0:
                continue
            if an.tokens[index][0].isupper():
                continue          # proper name or sentence-initial; leave alone
            if lowered[index - 1] in AUX_WORDS | {"not", "never"}:
                continue          # a verb form: "is sleeping" -> "is sleep"
            following = lowered[index + 1] if index + 1 < len(lowered) else ""
            if (following.isalpha() and following not in _AFTER_HEAD
                    and not following.endswith(("ing", "ed"))):
                continue          # compound modifier: "store window"
            if general.lower() in MASS_NOUNS and any(
                    t in _COUNT_DETERMINERS for t in lowered[max(0, index - 3):index]):
                continue          # "a chair" -> "a furniture"
            polarity = an.subject_polarity if index < an.aux else an.vp_polarity
            tokens = list(an.tokens)
            tokens[index] = general
            relation = FORWARD if polarity == UP else REVERSE
            return Operation(detokenise(tokens), relation,
                             f"hyper:{specific}->{general}", subject=index < an.aux)
    return None


# ===========================================================================
# CHAINS
# ===========================================================================
_HYPERNYM_TABLES: dict[int, dict] = {}


def _hypernym_table(lex) -> dict:
    key = id(lex)
    if key not in _HYPERNYM_TABLES:
        _HYPERNYM_TABLES[key] = hypernym_index(lex.hypernyms)
    return _HYPERNYM_TABLES[key]


def sample_chain(sentence: str, lex, rng: random.Random, *, max_ops: int = 2
                 ) -> Optional[tuple[str, int, str, bool]]:
    """Apply one or two operations and return (text, relation, tag chain,
    whether the subject noun phrase was edited).

    Chaining is what reaches COVER by the monotonicity route: replace the
    determiner with `no` (NEGATION), then add an adjective to the now
    downward-monotone subject (FORWARD), and ^ joined with < is cover.
    """
    used: set[str] = set()

    def pick(pool: list[str]) -> Optional[str]:
        """No filler twice in one chain: "an elderly boy is standing in the
        elderly cold water" is valid logic and terrible text."""
        options = [w for w in pool if w not in used]
        if not options:
            return None
        word = rng.choice(options)
        used.add(word)
        return word

    def adjective(s: str) -> Optional[Operation]:
        an = analyse(s)
        if an is None:
            return None
        site = rng.choice(["subject", "object"])
        animate = site == "subject" and \
            an.tokens[subject_head(an)].lower() in ANIMATE_NOUNS
        pool = [w for w in lex.adjectives if w.lower() not in THING_ADJECTIVES] \
            if animate else [w for w in lex.adjectives if w.lower() in ANY_NOUN_ADJECTIVES]
        word = pick(pool)
        return None if word is None else op_insert_adjective(s, word, site)

    def adverb(s: str) -> Optional[Operation]:
        word = pick(lex.adverbs)
        return None if word is None else op_insert_adverb(s, word)

    builders: list[Callable[[str], Optional[Operation]]] = []

    for quantifier, relation in QUANTIFIER_TABLE:
        builders.append(lambda s, q=quantifier, r=relation:
                        op_replace_determiner(s, q, r))
    if lex.adjectives:
        builders += [adjective] * 4
    if lex.adverbs:
        builders += [adverb] * 2
    builders.append(lambda s: op_negate_verb(s, rng.choice(["not", "never"])))
    if lex.hypernyms:
        table = _hypernym_table(lex)
        for _ in range(2):
            builders.append(
                lambda s: op_hypernym(s, candidates_for(s, table), rng))

    current, relation, tags = sentence, EQUIVALENCE, []
    subject_edited = verb_negated = False
    for step in range(rng.randint(1, max_ops)):
        rng.shuffle(builders)
        applied = None
        for build in builders:
            got = build(current)
            if not got or got.text.strip().lower() == current.strip().lower():
                continue
            is_vneg = got.tag.startswith("vneg:")
            if (is_vneg and subject_edited) or (got.subject and verb_negated):
                continue          # see Operation.subject
            applied = got
            subject_edited |= got.subject
            verb_negated |= is_vneg
            break
        if applied is None:
            break
        composed = join(relation, applied.relation)
        if composed is None:
            break                 # uninformative: stop and keep what we have
        current, relation, tags = applied.text, composed, tags + [applied.tag]

    if not tags or current.strip().lower() == sentence.strip().lower():
        return None
    return current, relation, "+".join(tags), subject_edited


# ===========================================================================
# GENERATION
# ===========================================================================
# Quantifier edits that change what the subject refers to. `some` and `at least
# one` are the bare indefinite again and keep the scene reading.
_SCENE_PRESERVING_QUANTIFIERS = {"quant:some", "quant:at_least_one"}


def _quantified(tag: str) -> bool:
    return any(t.startswith("quant:") and t not in _SCENE_PRESERVING_QUANTIFIERS
               for t in tag.split("+"))


class GeneratedPair(NamedTuple):
    a: str
    b: str
    rel: int
    source: str
    weight: float = 1.0
    # Cross rows built on a base pair with a set-valued label (`rel_set` on the
    # base): the composed label for EVERY member of that set. None inside means
    # the composition is undetermined for some member. Empty for every other
    # row. Computed without touching the rng, so generation is identical
    # whether or not the caller uses it.
    rel_set: tuple = ()
    # Cross rows: the (a, b) of the base pair, so a caller that later drops
    # the base can drop the row too. Empty for single-sentence rows.
    base: tuple = ()
    # Cross rows: (rho_a, rho_b), the relations of the edits on each side, so
    # that a caller can map any relation of the base the same way:
    # r -> join(join(CONVERSE[rho_a], r), rho_b). Empty otherwise.
    edit: tuple = ()


# Sources whose relation label is not trustworthy enough to compose through.
# A wrong base label does not stay wrong in one row: it propagates into every
# composition built on top of it. SICCK's own annotation has 19% unresolved
# rows and several resolved ones that do not survive checking, so its sentences
# are used (family 1 needs only the text) while its labels are not.
# PAWS argument swaps are paraphrase judgements, not natural-logic labels.
UNTRUSTED_BASE_SOURCES = ("sicck", "paws-swap", "paws-neg")


# The only corpora whose sentences are caption-shaped, which the surface analysis
# needs.
CAPTION_SOURCES = ("sick", "sick-neg", "sicck")


def generate(pairs, lex, rng: random.Random, *, per_class: int,
             side: str = "train", weight: float = 1.0,
             max_ops: int = 2, attempts_per_target: int = 40,
             untrusted: tuple = UNTRUSTED_BASE_SOURCES,
             caption_sources: Optional[tuple] = CAPTION_SOURCES,
             verbose: bool = True) -> list[GeneratedPair]:
    """Two families of rows, both labelled by composition.

    SINGLE - (S, m(S)). One sentence and a modified copy of itself. High lexical
    overlap with a label that can be any of the seven, so the relation cannot be
    read off the number of negation cues.

    CROSS - (m(A), m'(B)) from a base pair A r B, with the label composed as
    conv(rho_A) join r join rho_B. This is the SICCK construction proper, and it
    is where the genuinely hard rows come from.

    `pairs` may be any iterable of objects with .a, .b and .rel; only sentences
    that `analyse` accepts are touched, so passing the whole mixed corpus is
    fine and MNLI/PAWS rows will simply be skipped.
    """
    targets = {rel: per_class for rel in
               (EQUIVALENCE, FORWARD, REVERSE, NEGATION, ALTERNATION, COVER,
                INDEPENDENCE)}
    made: dict[int, int] = {rel: 0 for rel in targets}
    out: list[GeneratedPair] = []
    seen: set[tuple[str, str]] = set()

    def trusted(p) -> bool:
        source = getattr(p, "source", "") or ""
        return not source.split("/")[0].split(":")[0] in untrusted

    def caption(p) -> bool:
        if caption_sources is None:
            return True
        source = (getattr(p, "source", "") or "").split("/")[0].split(":")[0]
        return source in caption_sources

    pairs = [p for p in pairs if caption(p)]
    simple_pairs = [p for p in pairs
                    if is_simple(p.a) and is_simple(p.b) and trusted(p)]
    sentences = sorted({p.a for p in pairs if is_simple(p.a)}
                       | {p.b for p in pairs if is_simple(p.b)})
    rng.shuffle(sentences)
    rng.shuffle(simple_pairs)

    if verbose:
        print(f"  modifier generator ({side}): {len(sentences)} analysable "
              f"sentences, {len(simple_pairs)} analysable pairs with a "
              f"trusted base label")
    if not sentences:
        return out

    def record(a: str, b: str, rel: int, tag: str, limit=None,
               rel_set: tuple = (), base: tuple = (), edit: tuple = ()) -> bool:
        limit = targets if limit is None else limit
        if rel is None or made[rel] >= limit[rel]:
            return False
        if a.strip().lower() == b.strip().lower():
            return False
        key = (a.strip(), b.strip()) if a <= b else (b.strip(), a.strip())
        if key in seen:
            return False
        seen.add(key)
        out.append(GeneratedPair(a, b, rel, f"modif-{tag}/{side}", weight, rel_set,
                                 base, edit))
        made[rel] += 1
        return True

    # ---- family 1: a sentence against a modified copy of itself -----------
    # Half the quota each. Without the split, family 1 fills every class first
    # and the cross-pair rows - the genuinely hard ones, where the label is a
    # three-way composition rather than a single primitive - never get made.
    budget = per_class * attempts_per_target
    half = {rel: (count + 1) // 2 for rel, count in targets.items()}
    for _ in range(budget):
        if all(made[r] >= half[r] for r in (EQUIVALENCE, FORWARD, REVERSE,
                                            NEGATION, COVER, INDEPENDENCE)):
            break
        sentence = sentences[rng.randrange(len(sentences))]
        got = sample_chain(sentence, lex, rng, max_ops=max_ops)
        if not got:
            continue
        text, relation, tag, _ = got
        # Emit in the direction that still has room, so REVERSE is not starved
        # merely because FORWARD filled up first.
        if made[relation] < half[relation]:
            record(sentence, text, relation, f"self:{tag}", half)
        else:
            record(text, sentence, CONVERSE[relation], f"self:{tag}", half)

    # ---- family 2: the SICCK construction across a base pair --------------
    for _ in range(budget):
        if all(made[r] >= targets[r] for r in targets):
            break
        if not simple_pairs:
            break
        base = simple_pairs[rng.randrange(len(simple_pairs))]
        left = sample_chain(base.a, lex, rng, max_ops=1)
        right = sample_chain(base.b, lex, rng, max_ops=1)
        if left is None and right is None:
            continue
        a_text, rho_a, tag_a, subj_a = left or (base.a, EQUIVALENCE, "id", False)
        b_text, rho_b, tag_b, subj_b = right or (base.b, EQUIVALENCE, "id", False)
        base_set = getattr(base, "rel_set", ()) or ()
        # Operation.subject, across the pair: "the person in the white sweater
        # is drawing" / "the woman in the white sweater is not drawing" is a
        # NEGATION in one scene (the person is the woman), but composing the
        # hypernym step as a wider set gives COVER.
        negating = (tag_a.startswith("vneg:") or tag_b.startswith("vneg:") or
                    set(base_set or (base.rel,)) & {NEGATION, ALTERNATION, COVER})
        if (subj_a or subj_b) and negating:
            continue
        # SICK's exclusions (and covers) hold in the scene: "a man is jumping a
        # wall" / "a man is standing in front of a wall" are contradictory
        # only because the two men are the same man. A quantifier edit makes
        # the sentence speak of every man, and composing it with the scene
        # exclusion derives "some man is jumping a wall" FORWARD "no man is
        # standing in front of a wall", which is false. Entailments between the
        # bases (slicing |= cutting) hold for every individual and compose
        # safely.
        if (_quantified(tag_a) or _quantified(tag_b)) and \
                set(base_set or (base.rel,)) & {NEGATION, ALTERNATION, COVER}:
            continue
        composed = join(join(CONVERSE[rho_a], base.rel), rho_b)
        if composed is None:
            continue
        composed_set = tuple(join(join(CONVERSE[rho_a], r), rho_b) for r in base_set)
        record(a_text, b_text, composed, f"cross:{tag_a}|{tag_b}", rel_set=composed_set,
               base=(base.a, base.b), edit=(rho_a, rho_b))

    if verbose:
        summary = ", ".join(f"{RELATIONS[r]}={made[r]}" for r in targets if made[r])
        print(f"    produced {len(out)} rows: {summary}")
    return out



def modifier_pairs(pairs: list[Pair], lex: Lexicon, rng: random.Random,
                   per_class: int, side: str, weight: float = 1.0,
                   verbose: bool = True) -> list[Pair]:
    """The SICCK construction, with labels derived rather than annotated.

    See modifier_manufacture.py. Only caption-shaped sentences are touched, so
    passing the whole mixed corpus is safe: MNLI and PAWS rows are skipped.
    """
    generated = generate(pairs, lex, rng, per_class=per_class, side=side,
                            weight=weight, verbose=verbose)
    # A cross row built on a set-valued base pair (SICK contradiction or
    # neutral under --nli-label-sets) carries the composition for every member
    # of the set. If any member's composition is undetermined, the row's
    # relation is unknown and it is dropped; otherwise the set is its label.
    # Generation itself does not depend on this, so both label modes make the
    # same draws.
    bases = {(p.a, p.b): p for p in pairs}

    def labels(g) -> dict:
        # a cross row maps every label of its base by the same composition
        if not g.edit or g.base not in bases:
            return {}
        rho_a, rho_b = g.edit
        return derived_labels(bases[g.base],
                              lambda r: join(join(CONVERSE[rho_a], r), rho_b))

    out, undetermined = [], 0
    for g in generated:
        if not g.rel_set:
            out.append(Pair(g.a, g.b, g.rel, g.source, g.weight, base=g.base, **labels(g)))
        elif None in g.rel_set:
            undetermined += 1
        else:
            rel_set = tuple(sorted(set(g.rel_set)))
            out.append(Pair(g.a, g.b, g.rel, g.source, g.weight,
                            rel_set if len(rel_set) > 1 else (), base=g.base, **labels(g)))
    if undetermined and verbose:
        print(f"    {undetermined} cross rows dropped: composition undetermined "
              f"for part of the base pair's label set")
    return out
