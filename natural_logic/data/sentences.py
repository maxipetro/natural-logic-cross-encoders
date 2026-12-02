"""Sentence edits the generators share: word swaps and negation.

A swap replaces one word by a word the lexicon relates to it (an antonym, a rival
co-hyponym, a hypernym); a negation turns a sentence into its denial, by a
complementary antonym, an inserted "not" or a sentential frame ("It is false that
..."). Every edit refuses sentences where the surface rewrite would not have the
intended meaning (proper names, compounds, idioms, embedded clauses, questions).
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from functools import lru_cache
from typing import Optional

from .lexicon import Lexicon
from .modifiers import fix_articles


AUX = r"(is|are|was|were|has|have|had|can|could|will|would|does|do|did)"


NEGATION_CUES = {"no", "not", "nobody", "none", "nothing", "never", "neither",
                 "nor", "cannot", "cant", "without"}


# Only these are lowercased when a sentential frame is applied (never names such
# as "BBC" or "I").
FRAME_LOWERABLE = {
    "a", "an", "the", "this", "that", "these", "those", "there", "here",
    "it", "he", "she", "they", "we", "you", "his", "her", "its", "their",
    "our", "your", "my", "some", "any", "all", "every", "each", "both",
    "one", "two", "three", "many", "most", "much", "several", "few",
    "in", "on", "at", "by", "for", "from", "with", "without", "after",
    "before", "during", "under", "over", "between", "among", "about",
    "when", "while", "if", "because", "since", "although", "though",
    "is", "are", "was", "were", "has", "have", "had", "do", "does", "did",
    "no", "not", "nobody", "nothing", "never", "people", "men", "women",
}


@lru_cache(maxsize=100_000)
def _swap_pattern(src: str) -> re.Pattern:
    """Compiled once per lexicon entry rather than once per (sentence, entry)."""
    return re.compile(rf"(?<![\w-])({re.escape(src)})(?![\w-])")


_WORDS = re.compile(r"[A-Za-z][A-Za-z'-]*")


class SwapIndex:
    """word -> the lexicon entries that could fire on it.

    Inverts the loop. Instead of asking "does any of these 4,000 entries occur
    in this sentence", ask "which entries are keyed by a word this sentence
    actually contains". Sentences have a few dozen words, so the per-sentence
    cost stops depending on lexicon size - which is what makes a WordNet-sized
    lexicon affordable at all.
    """

    __slots__ = ("complementary", "alternation", "hypernym", "gradable")

    def __init__(self, lex: Lexicon):
        self.complementary: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.alternation: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.hypernym: dict[str, list[tuple[str, str]]] = defaultdict(list)

        for x, y in lex.complementary:
            self.complementary[x.lower()].append((x, y))
            self.complementary[y.lower()].append((y, x))
        self.gradable: set[tuple[str, str]] = set()
        for x, y in lex.gradable:
            self.alternation[x.lower()].append((x, y))
            self.alternation[y.lower()].append((y, x))
            self.gradable.update({(x.lower(), y.lower()), (y.lower(), x.lower())})
        for values in lex.value_sets:
            for x in values:
                for y in values:
                    if x != y:
                        self.alternation[x.lower()].append((x, y))
        for specific, general in lex.hypernyms:
            self.hypernym[specific.lower()].append((specific, general))

    @staticmethod
    def _lookup(table: dict, sentence: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        # dict.fromkeys, not set(): candidate order feeds rng.choice, and set
        # order depends on PYTHONHASHSEED, which made builds irreproducible.
        for word in dict.fromkeys(_WORDS.findall(sentence.lower())):
            hit = table.get(word)
            if hit:
                out.extend(hit)
        return out

    def for_negation(self, sentence: str):
        return self._lookup(self.complementary, sentence)

    def for_alternation(self, sentence: str):
        return self._lookup(self.alternation, sentence)

    def for_hypernym(self, sentence: str):
        return self._lookup(self.hypernym, sentence)


def _swap_word(sentence: str, src: str, dst: str) -> Optional[str]:
    """Context-free lexical substitution, with guards.

    Three refusals, all of them for the same reason - a swap that lands in a
    proper name produces a string that is not a proposition, so whatever label
    the derivation assigns is meaningless:

      capitalised match     "New South Wales" -> "New north Wales"
      match next to a capital   "South China Morning Post"
      compound-internal     "state-wide" -> "state-narrow"

    And one change: every occurrence is replaced, not the first. Replacing one
    of two left "Small Business Saturday ... Small Business Saturday" internally
    inconsistent, which is worse than either doing it everywhere or not at all.
    """
    pattern = _swap_pattern(src)
    matches = list(pattern.finditer(sentence))
    if not matches:
        return None
    for match in matches:
        if match.group(1)[0].isupper():
            return None                      # proper name, or sentence-initial
        after = sentence[match.end():].lstrip()
        if after[:1].isupper():
            return None                      # modifier of a proper name
    out = fix_articles(pattern.sub(dst, sentence))
    return out if out != sentence else None


def _normalise_tokens(text: str) -> list[str]:
    text = re.sub(r"n't\b", " not", text.lower())
    text = text.replace("cannot", "can not")
    return re.findall(r"[a-z]+", text)


def _has_negation_cue(text: str) -> bool:
    return any(tok in NEGATION_CUES for tok in _normalise_tokens(text))


_FRAMED = re.compile(
    r"^\s*(it is (not the case|false|not true|untrue) that|nobody would (say|claim) that)\b",
    re.I)


# ===========================================================================
# NEGATION
# ===========================================================================
_INDEX_CACHE: dict[int, SwapIndex] = {}


def swap_index(lex: Lexicon) -> SwapIndex:
    """One index per lexicon, built on first use and reused for the whole run."""
    key = id(lex)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = SwapIndex(lex)
    return _INDEX_CACHE[key]


# Where an antonym swap may land.
_COPULA = {"is", "are", "was", "were", "be", "been", "being", "am"}


# What may follow a predicative adjective without the adjective turning out to
# be attributive ("is light industrial subdivisions"), compared ("is more
# flexible than"), or one conjunct of several ("was accurate and useful").
_PREDICATE_FOLLOWERS = {"", ".", "!", ";", "in", "on", "at", "to", "from", "of",
                        "for", "with", "by", "about", "during", "after",
                        "before", "since", "until", "under", "within", "without",
                        "throughout", "towards", "toward", "into", "upon"}


_SITE_TOKEN = re.compile(r"[\w'’-]+|[^\w\s]")


_IRREGULAR_PARTICIPLES = {
    "paid", "known", "shown", "sold", "built", "made", "held", "told", "found",
    "kept", "left", "lost", "won", "done", "seen", "taken", "given", "written",
    "broken", "spoken", "chosen", "worn", "torn", "sworn", "born", "borne",
    "read", "said", "sent", "spent", "bought", "brought", "caught", "taught",
    "thought", "fought", "hidden", "forgotten", "forgiven", "eaten", "driven",
    "ridden", "shaken", "stolen", "frozen", "woken", "proven", "sung", "hung",
}


def _looks_like_participle(word: str) -> bool:
    w = word.lower()
    return w.endswith("ed") or w in _IRREGULAR_PARTICIPLES


def predicative_site_ok(sentence: str, src: str, *, require_definite: bool) -> bool:
    """True when `src` occurs exactly once, directly after a copula, in the main
    clause, and is followed by nothing that extends it. Refused:
      compound-internal    "quantum mechanical transitions" -> "quantum nonmechanical"
      degree / comparative "very wary" -> "very unwary", "a more flexible system"
      attributive          "the possible requirement", "a historical language"
      one conjunct         "accurate and useful" -> "inaccurate and useful"
    With `require_definite` the subject must also be definite, a pronoun or a
    proper name: "A man is alive" / "A man is dead" can both be true.
    """
    if not is_proposition(sentence):
        return False
    toks = _SITE_TOKEN.findall(sentence)
    low = [t.lower() for t in toks]
    hits = [i for i, t in enumerate(low) if t == src.lower()]
    if len(hits) != 1:
        return False
    i = hits[0]
    if i == 0 or low[i - 1] not in _COPULA:
        return False
    following = low[i + 1] if i + 1 < len(low) else ""
    if following not in _PREDICATE_FOLLOWERS:
        return False
    # A participle after a copula followed by a phrase is usually a passive
    # verb, not an adjective: "were paid in cash" / "were unpaid in cash".
    if _looks_like_participle(src) and following not in ("", ".", "!", ";"):
        return False
    prefix = " ".join(toks[:i - 1])
    if not prefix or _SCOPE_BREAKERS.search(prefix):
        return False
    if _COORDINATION.search(" ".join(toks[i + 1:])):
        return False
    if require_definite and not _definite_subject(prefix):
        return False
    return True


def semantic_negation(sentence: str, index: "SwapIndex", rng: random.Random,
                      usable=None) -> Optional[tuple[str, str]]:
    """Swap a COMPLEMENTARY antonym: dead -> alive. A true contradictory with no
    negation cue anywhere, which is the only kind of NEGATION row that does not
    teach the model to count "not"s.

    Refused under an existing negation. "There was no money available" ->
    "There was no money unavailable" is not the contradictory of anything: the
    swap happens inside the scope of `no`, so both sentences can be false.
    """
    if _has_negation_cue(sentence):
        return None
    candidates = index.for_negation(sentence)
    rng.shuffle(candidates)
    for src, dst in candidates:
        tag = f"antonym:{src}->{dst}"
        if usable is not None and not usable(tag):
            continue
        if not predicative_site_ok(sentence, src, require_definite=True):
            continue
        out = _swap_word(sentence, src, dst)
        if out:
            return out, tag
    return None


def semantic_alternation(sentence: str, index: "SwapIndex", rng: random.Random,
                         usable=None) -> Optional[tuple[str, str]]:
    """Swap a GRADABLE antonym or a rival value from an exclusive set.

    Both give contraries, not contradictories: water can be neither hot nor
    cold, an animal can be neither a cat nor a dog. Also refused under an
    existing negation, for the same scope reason as above.
    """
    if _has_negation_cue(sentence):
        return None
    candidates = index.for_alternation(sentence)
    rng.shuffle(candidates)
    for src, dst in candidates:
        antonym = (src.lower(), dst.lower()) in index.gradable
        tag = f"{'gradable' if antonym else 'value'}:{src}->{dst}"
        if usable is not None and not usable(tag):
            continue
        # an antonym swap is only a contrary of the whole sentence in
        # predicative position. Nouns from value sets are not gated here.
        if antonym and not predicative_site_ok(sentence, src, require_definite=False):
            continue
        out = _swap_word(sentence, src, dst)
        if out:
            return out, tag
    return None


# Words the corpus writes in lowercase mid-sentence far more often than
# capitalised: common words, which a frame may lowercase ("It is false that
# Clean air has benefits" -> "clean air"). Names stay capitalised ("Paolo",
# "Kerri"), as do acronyms and "I". Filled by register_common_words() before
# generation; FRAME_LOWERABLE alone missed 3 of 20 frames in the hand check.
_COMMON_WORDS: set[str] = set()


def register_common_words(sentences) -> None:
    from collections import Counter
    lower, upper = Counter(), Counter()
    for text in sentences:
        # Capitals after a full stop are sentence starts, not names: MNLI
        # premises run to several sentences ("... . However, ...").
        prev = "."
        for tok in re.findall(r"[A-Za-z]+|[.!?]", text):
            if tok.islower():
                lower[tok] += 1
            elif tok[0].isupper() and tok[1:].islower() and prev not in ".!?":
                upper[tok.lower()] += 1
            prev = tok
    _COMMON_WORDS.clear()
    _COMMON_WORDS.update(w for w, n in lower.items() if n >= 3 and n >= 3 * upper[w])


def _lowerable(word: str) -> bool:
    """Contractions count by their first part: "It's", "There's" ("I'm" stays)."""
    word = re.match(r"[A-Za-z]*", word).group(0)
    low = word.lower()
    return word[:1].isupper() and low != "i" and (
        low in FRAME_LOWERABLE or (low in _COMMON_WORDS and word[1:].islower()))


# Not a sentence a frame can deny: brackets, quotes or symbols first ("(Not
# important to G.W., who ..."), or a headword definition ("PROCESS - The
# organized method ...").
_UNFRAMEABLE = re.compile(r"^(?:[^A-Za-z0-9]|[A-Z]{2,}\s+[-:])")


_FINITE = re.compile(
    r"\b(is|are|was|were|be|been|am|has|have|had|do|does|did|can|could|will|"
    r"would|shall|should|may|might|must|'s|'re|'ve|'ll|'d|n't)\b", re.I)


_NOT_VERBS_IN_S = {"as", "his", "its", "this", "us", "thus", "yes", "less",
                   "unless", "across", "perhaps", "always", "sometimes", "news",
                   "species", "series", "various", "famous", "previous",
                   "serious", "numerous", "always", "towards", "afterwards"}


def frameable(text: str) -> bool:
    """A declarative sentence with a finite verb, which a frame can deny.

    The hand check found frames around fragments: "It is false that even
    U.S.", "It is false that the taxi, sir", "It is false that injury as a
    motivator to reduce drinking", and around questions inside multi-sentence
    MNLI premises. Without a parser the verb test is crude: an auxiliary or
    modal, or a lowercase word after the first ending in -s or -ed. A false
    refusal costs one generated row."""
    if _UNFRAMEABLE.match(text) or "?" in text or len(text.split()) < 4:
        return False
    if _FINITE.search(text):
        return True
    return any(w.endswith(("s", "ed")) and w not in _NOT_VERBS_IN_S and len(w) > 3
               for w in re.findall(r"\b[a-z]+\b", text.split(" ", 1)[1]))


def _apply_frame(sentence: str, lex: Lexicon, rng: random.Random) -> str:
    s = sentence.strip().rstrip(".!;: ")
    words = s.split(" ", 2)
    first = words[0] if words else ""
    second = words[1] if len(words) > 1 else ""
    # "Organ Grinder is a copper coloured ale": a capitalised next word makes
    # the first one part of a name.
    if _lowerable(first) and (first.lower() in FRAME_LOWERABLE
                              or not second[:1].isupper()):
        s = s[0].lower() + s[1:]
    return rng.choice(lex.frames).format(s)


_QUESTION_OPENER = re.compile(
    rf"^\s*(who|what|when|where|why|how|which|{AUX}|may|might|must|shall)\b", re.I)


# ---------------------------------------------------------------------------
# Subjects and clauses
# ---------------------------------------------------------------------------
_SUBJECT_DEFINITE = {"the", "this", "that", "these", "those", "his", "her",
                     "its", "their", "our", "my", "your"}


_SUBJECT_PRONOUN = {"i", "you", "he", "she", "it", "we", "they"}


_SUBJECT_NOT_DEFINITE = {
    "a", "an", "some", "any", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "several", "many", "few", "most", "all",
    "every", "each", "both", "no", "there", "here", "none", "nobody",
    "somebody", "someone", "everyone", "everybody", "anyone", "people",
}


_SCOPE_BREAKERS = re.compile(
    r"[,;:()\"]|\b(who|whom|whose|which|that|where|when|while|because|although|"
    r"though|if|unless|since|than|whether|whereas|so|as)\b", re.I)


_COORDINATION = re.compile(r"\b(and|but|or|nor)\b", re.I)


_SPOKEN_OPENER = re.compile(
    r"^\s*(yeah|yes|no|oh|uh|um|well|okay|ok|so|and|but|or|right|bye|hi|hello|"
    r"hm+|huh|gosh|wow|anyway)\b", re.I)


def is_proposition(text: str) -> bool:
    """A declarative sentence with a truth value, which is the only thing that
    has a negation or stands in an entailment relation.

    Refused: questions and exclamations, fragments under three words, all-caps
    headlines, spoken-transcript openers ("yeah", "uh", "so"), and lowercase
    starts (MNLI telephone transcription).
    """
    t = text.strip()
    if len(re.findall(r"[A-Za-z']+", t)) < 3:
        return False
    if t.endswith(("?", "!")) or t.isupper():
        return False
    if _SPOKEN_OPENER.match(t) or t[:1].islower():
        return False
    return True


# Verbs that take a complement clause without "that". Before the auxiliary they
# mean the auxiliary belongs to the embedded clause.
_EMBEDDING_VERB = re.compile(
    r"\b(say|says|said|think|thinks|thought|believe[sd]?|know|knows|knew|"
    r"find|finds|found|learn(s|ed|t)?|feel|feels|felt|hear|hears|heard|see|sees|"
    r"saw|realis\w*|realiz\w*|notic\w*|claim\w*|report\w*|argu\w*|"
    r"suggest\w*|show|shows|showed|hop(e|es|ed)|wish\w*|expect\w*|assum\w*|"
    r"decid\w*|discover\w*|guess\w*|figur\w*|insist\w*|admit\w*|tell|tells|"
    r"told|mean|means|meant|explain\w*|announc\w*|stat(e|es|ed)|not(e|es|ed)|"
    r"agree[sd]?|den(y|ies|ied)|doubt\w*|understand\w*|understood|"
    r"remember\w*|forg[eo]t\w*|recall\w*|ensur\w*|predict\w*|"
    r"confirm\w*|prov(e|es|ed))\b", re.I)


_PRONOUN_SUBJECT_EXTRAS = {"also", "still", "just", "all", "both", "too"}


def _subject_only(prefix: str) -> bool:
    """The words before the auxiliary look like a subject noun phrase and no
    more. A pronoun takes at most an adverb ("He also ..."), anything else no
    clause-embedding verb and no past-tense -ed word after its first word. A
    false refusal only means a frame instead, which is always safe."""
    words = re.findall(r"[A-Za-z'-]+", prefix)
    if not words:
        return False
    if words[0].lower() in _SUBJECT_PRONOUN:
        return all(w.lower().endswith("ly") or w.lower() in _PRONOUN_SUBJECT_EXTRAS
                   for w in words[1:])
    rest = " ".join(words[1:])
    return not _EMBEDDING_VERB.search(rest) and not any(
        w.lower().endswith("ed") for w in words[1:])


def _definite_subject(prefix: str) -> bool:
    words = prefix.split()
    if not words:
        return False
    first = words[0].strip("\"'`")
    low = first.lower()
    if low in _SUBJECT_NOT_DEFINITE:
        return False
    if low in _SUBJECT_DEFINITE or low in _SUBJECT_PRONOUN:
        return True
    return first[:1].isupper() and not _lowerable(first)   # proper name


def frame_negation(sentence: str, lex: Lexicon, rng: random.Random) -> Optional[str]:
    """Sentential frame only. Always the contradictory of the whole sentence,
    whatever its determiners and clause structure, which is what COVER and
    (A, not-A') FORWARD require."""
    s = sentence.strip().rstrip(".")
    if not s or _FRAMED.match(s) or not is_proposition(s) or not frameable(s):
        return None
    return fix_articles(_apply_frame(s, lex, rng))


def syntactic_negation(sentence: str, lex: Lexicon, rng: random.Random
                       ) -> Optional[str]:
    """Auxiliary negation where it is safe, a sentential frame otherwise.

    Auxiliary insertion requires all of:
      - a definite, pronoun or proper-name subject. "A man is not sitting" is
        not the denial of "A man is sitting"; the modifier generator labels
        that edit INDEPENDENCE, and the corpus must not say both.
      - no subordinator, relative pronoun or comma before the auxiliary, so the
        auxiliary belongs to the main clause ("... so that they also have not
        frequency conversion units" negated an embedded clause).
      - no verb before it (_subject_only), so the auxiliary is not that of a
        bare complement clause: "He later found out the incident had not been
        caused by ..." denies the complement, not the finding.
      - no coordination after it, so the negation covers the whole predicate
        ("... is not throwing mud and is approaching a bend" negated one
        conjunct: that is ALTERNATION).
      - not have/has/had + noun phrase ("Ann had not a daughter") and not
        do/does/did (the next word is rarely a bare verb in mined text).
    Anything else gets a frame, which is always a true negation. Fragments,
    questions and transcripts get nothing.
    """
    s = sentence.strip().rstrip(".")
    if not s:
        return None
    if _FRAMED.match(s):
        return None          # never stack frames: "It is not not the case that"
    if not is_proposition(s) or not frameable(s):
        return None

    inverted = bool(_QUESTION_OPENER.match(s))
    if not inverted and not _has_negation_cue(s):
        match = re.search(rf"\b{AUX}\b", s, flags=re.I)
        if match and rng.random() < 0.75:
            prefix, tail = s[:match.start()], s[match.end():]
            aux = match.group(1).lower()
            safe = (
                1 <= len(prefix.split()) <= 8
                and not _SCOPE_BREAKERS.search(prefix)
                and _definite_subject(prefix)
                and _subject_only(prefix)
                and not _COORDINATION.search(tail)
                and not re.match(r"\s+(not|n't)\b", tail, re.I)
                and aux not in ("do", "does", "did")
                and not (aux in ("has", "have", "had") and
                         re.match(r"\s+(a|an|the|no|some|any|\d+|his|her|their|its)\b",
                                  tail, re.I))
            )
            if safe:
                return fix_articles(s[:match.end()] + " not" + tail + ".")
    return fix_articles(_apply_frame(s, lex, rng))


# Context guards for value swaps.
_YOUTH_NOUNS = {"child", "children", "girl", "girls", "boy", "boys", "baby",
                "babies", "kid", "kids", "toddler", "toddlers", "puppy",
                "puppies", "kitten", "kittens", "student", "students",
                "teenager", "teenagers", "infant", "infants", "calf", "foal"}


_PERSON_NOUNS = {"man", "men", "woman", "women", "person", "people", "child",
                 "children", "politician", "politicians", "community",
                 "communities", "voter", "voters", "student", "students",
                 "american", "americans", "leader", "leaders", "family",
                 "families", "officer", "officers", "player", "players",
                 "girl", "boy", "girls", "boys", "population", "residents"}


_AGE_WORDS = {"young", "elderly", "old"}


_COLOUR_WORDS = {"black", "white", "pink", "golden", "brown", "red", "yellow"}


_CLAUSE_BREAKERS = re.compile(
    r"[;:?!]|\.\s+[A-Z]|\b(because|although|though|whereas|unless|while|if|"
    r"whether)\b", re.I)


# Compounds a value swap must not enter.
_COMPOUND_HEADS_BEFORE = {"hot", "corn", "sea", "prairie", "top", "guide",
                          "police", "sheep", "sled", "lap", "water", "rocking",
                          "air", "steel", "bass", "dirt", "kick", "jet", "oil",
                          "cast", "sheet", "roller", "beach", "ice", "field",
                          "table", "snare", "kettle", "street", "wheelchair",
                          "cement", "fire", "garbage", "pickup", "dump", "tow",
                          "food", "race", "cable", "stock", "toy", "moped",
                          "motor", "iced", "rocket", "trail", "mountain"}


_EQUIPMENT_AFTER = {"cap", "caps", "hat", "hats", "bat", "bats", "glove",
                    "gloves", "jersey", "jerseys", "racket", "rackets",
                    "racquet", "club", "clubs", "stick", "sticks", "helmet",
                    "helmets", "shoes", "pick", "bow", "pedal", "pedals",
                    "fish", "food", "sled", "tail", "wheel", "wheels", "ball",
                    "balls", "goalkeeper", "goalie", "puck", "net", "rink",
                    "course", "candy", "hero", "house", "shop", "table",
                    "set", "tails", "store", "bar", "maker", "pot", "beans"}


# Sport names double as the name of their ball: "serve a volleyball" ->
# "serve a soccer". After a determiner the word is the ball.
_SPORTS = {"soccer", "baseball", "basketball", "tennis", "volleyball", "hockey",
           "golf", "rugby", "football"}


_DETERMINERS = {"a", "an", "the", "his", "her", "their", "its", "my", "our",
                "your", "this", "that"}


# ... unless the sport word modifies one of these: "a basketball player".
_SPORT_HEADS = {"player", "players", "team", "teams", "game", "games", "match",
                "court", "field", "uniform", "uniforms", "coach", "fan", "fans",
                "league", "practice", "tournament", "pitch", "goal", "star"}


def _single_clause(sentence: str, max_words: int = 30) -> bool:
    s = sentence.strip()
    return (len(s.split()) <= max_words and not _CLAUSE_BREAKERS.search(s[:-1])
            and is_proposition(s))


def _swap_context_ok(sentence: str, method: str) -> bool:
    """Reject swaps whose output is nonsense or not exclusive in this sentence:
    "young child" -> "elderly child", "black politicians" -> "pink politicians"."""
    m = re.match(r"(?:value|gradable):([^-]+)->(.+)$", method)
    if not m:
        return True
    src, dst = m.group(1).lower(), m.group(2).lower()
    words = re.findall(r"[A-Za-z']+", sentence.lower())
    for i, w in enumerate(words):
        if w != src:
            continue
        if i > 0 and words[i - 1] in _COMPOUND_HEADS_BEFORE:
            return False          # "hot dog", "police dog"
        if (src in _SPORTS and set(words[max(0, i - 2):i]) & _DETERMINERS
                and (i + 1 == len(words) or words[i + 1] not in _SPORT_HEADS)):
            return False          # "a (blue) volleyball" is a ball
        if (i > 0 and words[i - 1] in ("or", "and")) or \
                (i + 1 < len(words) and words[i + 1] in ("or", "and")):
            return False          # "a snack or lunch" -> "a snack or dinner"
        if i + 1 == len(words):
            continue
        nxt = words[i + 1]
        if nxt in _EQUIPMENT_AFTER or (dst.endswith("ball") and nxt.startswith("ball")):
            return False          # "baseball cap" -> "tennis cap", "volleyball ball"
        if (src in _AGE_WORDS or dst in _AGE_WORDS) and nxt in _YOUTH_NOUNS:
            return False
        if (src in _COLOUR_WORDS or dst in _COLOUR_WORDS) and nxt in _PERSON_NOUNS:
            return False
    return True


def negate(sentence: str, lex: Lexicon, rng: random.Random,
           prefer_semantic: float = 0.7, usable=None) -> tuple[Optional[str], str]:
    """Return (negated sentence or None, method tag).

    None when there is no clean denial (a sentence already wrapped in a negation
    frame).

    The method is recorded in `source`, so accuracy can be reported split by how
    the example was produced - the quickest way to see whether the model learned
    the semantics or the generator.
    """
    if rng.random() < prefer_semantic:
        got = semantic_negation(sentence, swap_index(lex), rng, usable)
        if got:
            return got
    return syntactic_negation(sentence, lex, rng), "syntactic"


