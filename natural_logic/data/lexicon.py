"""The lexicon of the generators: antonyms, co-hyponyms, hypernyms and modifiers.

    python -m natural_logic.data.lexicon build-cache   # WordNet -> data/wordnet_lexicon.json (needs nltk)

The relation a word swap creates depends on the kind of word pair:

    WordNet antonyms, one morphologically derived from the other
        (legal / illegal)                  complementary  ->  negation
    other WordNet antonyms (hot / cold)    gradable       ->  alternation
    WordNet co-hyponyms (cat / dog)        exclusive set  ->  alternation
    WordNet hypernyms (guitar / instrument)                ->  forward

The WordNet extraction is cached in data/wordnet_lexicon.json (shipped), and the
generators read only that file and the hand-curated tables below. The train and
dev lexicons share no surface form, so a model cannot score on dev by remembering
train words.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .. import paths


# ---------------------------------------------------------------------------
# Surface forms a context-free regex swap cannot handle. _swap_word has no POS
# tagger and no word-sense disambiguation, so "light" in "the light is on"
# becomes "the heavy is on". WordNet will happily offer all of these.
# ---------------------------------------------------------------------------
POLYSEMOUS = {
    "light", "hard", "fine", "right", "left", "fair", "mean", "close", "second",
    "minute", "kind", "sound", "well", "still", "just", "even", "present",
    "content", "object", "subject", "novel", "mine", "spring", "fall", "may",
    "march", "august", "orange", "rose", "saw", "back", "long", "short", "flat",
    "sharp", "dull", "odd", "plain", "current", "major", "minor", "free", "last",
    "bear", "bank", "board", "bright", "case", "charge", "count", "course",
    "cover", "credit", "draw", "fast", "figure", "fire", "form", "ground",
    "issue", "lead", "line", "match", "matter", "order", "party", "place",
    "point", "post", "press", "race", "run", "scale", "sense", "set", "sign",
    "state", "stock", "story", "strike", "term", "type", "value", "watch",
    "will", "work", "yard", "plant", "position", "instance", "stance", "focus",
    "voice", "patient", "principal", "capital", "interest", "note", "record",
}


# Prefixes that genuinely negate. `in-/im-/ir-/il-` are Latinate and frequently
# non-negating (invaluable, inflammable, incorporation, invoice), so they are
# only trusted when WordNet independently confirms antonymy AND the stem is a
# free-standing adjective. That combination is enforced in _is_derived below.
NEGATING_PREFIXES = ("un", "non", "dis", "in", "im", "ir", "il", "a")


# `un-` on these stems does not negate.
DERIVATION_BLOCKLIST = {
    "uniform", "union", "unit", "unite", "united", "universal", "universe",
    "university", "unique", "under", "until", "uncle", "index", "indeed",
    "industry", "infant", "influence", "inform", "initial", "injury", "inner",
    "input", "insect", "inside", "install", "instant", "institute", "instrument",
    "insurance", "intend", "interest", "internal", "invite", "involve",
    "important", "impose", "improve", "impress", "income", "increase", "indiana",
    "district", "discuss", "discover", "display", "dispose", "distance",
    "distinct", "disease", "dismiss", "discourse", "discount", "dissolve",
    "illustrate", "image", "imagine", "irrigate", "iron", "island", "issue",
    "about", "above", "across", "after", "again", "against", "along", "among",
    "around", "away", "alive", "alone",
}


# ===========================================================================
# LEXICON CONTAINER
# ===========================================================================
@dataclass
class Lexicon:
    """Everything the manufacturing step is allowed to use on one side of the
    train/dev split. The two sides must share nothing, or a model that memorises
    either scores on the other."""

    name: str
    frames: list[str]
    complementary: list[tuple[str, str]] = field(default_factory=list)
    gradable: list[tuple[str, str]] = field(default_factory=list)
    value_sets: list[list[str]] = field(default_factory=list)
    # (specific, general) with specific |= general. Drives FORWARD without
    # touching negation at all.
    hypernyms: list[tuple[str, str]] = field(default_factory=list)
    # Adjective / adverb fillers for the modifier-insertion generator.
    adjectives: list[str] = field(default_factory=list)
    adverbs: list[str] = field(default_factory=list)

    def vocabulary(self) -> set[str]:
        out: set[str] = set()
        for a, b in self.complementary + self.gradable + self.hypernyms:
            out.update({a.lower(), b.lower()})
        for values in self.value_sets:
            out.update(v.lower() for v in values)
        out.update(w.lower() for w in self.adjectives + self.adverbs)
        return out

    def describe(self) -> str:
        return (f"{self.name}: {len(self.complementary)} complementary, "
                f"{len(self.gradable)} gradable, {len(self.value_sets)} value sets, "
                f"{len(self.hypernyms)} hypernym pairs, "
                f"{len(self.adjectives)} adjectives, {len(self.adverbs)} adverbs")


# ===========================================================================
# CURATED TABLES
# ===========================================================================
# Merged into the WordNet entries as a high-precision core; every entry was
# checked by hand.
CURATED_COMPLEMENTARY = [
    ("dead", "alive"), ("married", "unmarried"), ("awake", "asleep"),
    ("legal", "illegal"), ("possible", "impossible"), ("finite", "infinite"),
    ("guilty", "innocent"), ("mortal", "immortal"), ("visible", "invisible"),
    ("employed", "unemployed"), ("occupied", "vacant"),
    ("conscious", "unconscious"), ("valid", "invalid"),
    ("correct", "incorrect"), ("edible", "inedible"),
    ("complete", "incomplete"), ("indoors", "outdoors"),
    ("optional", "mandatory"), ("audible", "inaudible"),
    ("voluntary", "compulsory"), ("reversible", "irreversible"),
    ("solvable", "unsolvable"), ("finished", "unfinished"),
    ("literate", "illiterate"), ("rational", "irrational"),
    ("open", "closed"), ("sober", "intoxicated"), ("armed", "unarmed"),
    ("paid", "unpaid"), ("known", "unknown"), ("sealed", "unsealed"),
    ("published", "unpublished"), ("insured", "uninsured"),
    ("locked", "unlocked"), ("curable", "incurable"),
    ("avoidable", "unavoidable"), ("legible", "illegible"),
    ("even", "odd"), ("present", "absent"),
]


CURATED_GRADABLE = [
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("happy", "sad"),
    ("easy", "difficult"), ("cheap", "expensive"), ("bright", "dim"),
    ("loud", "quiet"), ("strong", "weak"), ("clean", "dirty"),
    ("rich", "poor"), ("thick", "thin"), ("wide", "narrow"),
    ("deep", "shallow"), ("crowded", "empty"), ("noisy", "silent"),
    ("smooth", "rough"), ("gentle", "harsh"), ("ancient", "modern"),
    ("tidy", "messy"), ("polite", "rude"), ("calm", "frantic"),
    ("humid", "dry"), ("cheerful", "gloomy"), ("generous", "stingy"),
    ("brave", "timid"), ("young", "elderly"), ("early", "late"),
    ("near", "distant"), ("safe", "dangerous"), ("simple", "complex"),
    ("common", "rare"), ("warm", "chilly"), ("sweet", "bitter"),
    ("steep", "gradual"), ("firm", "flimsy"), ("eager", "reluctant"),
    ("famous", "obscure"), ("wealthy", "destitute"), ("spacious", "cramped"),
]


CURATED_VALUE_SETS = [
    ["red", "green", "blue", "yellow", "purple"],
    ["black", "white", "pink", "golden"],
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    ["wooden", "metal", "plastic", "ceramic"],
    ["circular", "square", "triangular", "rectangular"],
    ["breakfast", "lunch", "dinner"],
    ["Spanish", "German", "Italian", "Portuguese"],
    ["Danish", "Finnish", "Hungarian", "Turkish"],
    ["summer", "autumn", "winter"],
    ["cotton", "wool", "silk", "leather"],
    ["oval", "hexagonal", "cylindrical"],
    ["January", "February", "September", "November"],
    # Caption sets: the swaps run on SICK / SNLI captions. Each set is exclusive
    # for one referent in one scene ("a man is playing the guitar" / "... the
    # piano"), which is the reading the swaps assume.
    ["dog", "cat", "horse", "cow", "sheep", "goat", "rabbit", "duck"],
    ["soccer", "baseball", "basketball", "tennis", "volleyball", "hockey",
     "golf", "rugby"],
    ["guitar", "piano", "violin", "drum", "flute", "trumpet", "saxophone",
     "cello", "harp", "accordion"],
    ["bicycle", "motorcycle", "scooter", "skateboard", "unicycle"],
]


CURATED_HYPERNYMS = [
    ("guitar", "instrument"), ("violin", "instrument"), ("trumpet", "instrument"),
    ("dog", "animal"), ("cat", "animal"), ("horse", "animal"), ("bird", "animal"),
    ("man", "person"), ("woman", "person"), ("boy", "child"), ("girl", "child"),
    ("child", "person"), ("apple", "fruit"), ("banana", "fruit"),
    ("onion", "vegetable"), ("potato", "vegetable"), ("car", "vehicle"),
    ("truck", "vehicle"), ("bicycle", "vehicle"), ("motorcycle", "vehicle"),
    ("hammer", "tool"), ("knife", "tool"), ("rose", "flower"),
    ("oak", "tree"), ("salmon", "fish"), ("chair", "furniture"),
    ("table", "furniture"), ("shirt", "garment"), ("jacket", "garment"),
]


CURATED_ADJECTIVES_A = ["happy", "green", "elderly", "tired", "quiet"]


CURATED_ADJECTIVES_B = ["sad", "brown", "young", "eager", "noisy"]


CURATED_ADVERBS_A = ["elegantly", "quickly", "carefully"]


CURATED_ADVERBS_B = ["abnormally", "slowly", "clumsily"]


TRAIN_FRAMES = ["It is not the case that {}.", "It is false that {}."]


# Sentential negation frames. Every frame is truth-conditionally equivalent to
# "not X".
DEV_FRAMES = ["It is not true that {}.", "It is untrue that {}."]


# The version of the extraction below; a cache of another version is refused.
CACHE_VERSION = 2


# Co-hyponym value sets are only taken from these hypernyms: categories whose
# members cannot both describe one thing in one scene (siblings in an arbitrary
# synset are rarely exclusive in the sense a sentence uses). Names missing from
# the installed WordNet are skipped with a warning.
EXCLUSIVE_CATEGORIES = (
    "chromatic_color.n.01", "season.n.02", "meal.n.01",
    "day_of_the_week.n.01", "gregorian_calendar_month.n.01",
    "edible_fruit.n.01", "beverage.n.01", "motor_vehicle.n.01",
    "stringed_instrument.n.01", "keyboard_instrument.n.01",
    "wind_instrument.n.01", "percussion_instrument.n.01",
    "field_game.n.01", "court_game.n.01", "team_sport.n.01",
    "canine.n.02", "feline.n.01", "bovid.n.01", "equine.n.01",
    "fabric.n.01", "metallic_element.n.01",
)


# Minimum SemCor frequency (lemma.count()) for a swap word. Zero-count lemmas
# are what put "dint", "vesper", "telemark" and "quagga" into the corpus.
MIN_LEMMA_COUNT = 1


# Fillers are inserted into sentences, not swapped, so they need to be words a
# caption writer would use: "chemisorptive", "getatable" and "crapulent" had
# count 0.
MIN_FILLER_COUNT = 5


# Adjectives whose denotation is not a subset of the noun's, or that presuppose
# something the sentence cannot support: `a former man is sitting` does not
# entail `a man is sitting`.
NON_INTERSECTIVE_ADJECTIVES = {
    "former", "alleged", "fake", "counterfeit", "future", "past", "would-be",
    "so-called", "potential", "possible", "probable", "likely", "apparent",
    "supposed", "reputed", "erstwhile", "one-time", "prospective", "mere",
    "utter", "sheer", "principal", "chief", "main", "sole", "only", "very",
    "same", "different", "certain", "particular", "specific", "real", "true",
    "unable", "putative", "extinct", "moribund", "imaginary", "fictional",
    "fictitious", "hypothetical", "mock", "nominal", "pseudo", "virtual",
    "quondam", "sometime", "onetime", "ostensible", "purported", "presumed",
    "unlikely", "impossible", "nonexistent", "false", "artificial", "toy",
}


# Adverbs that do not restrict the event: the sentence with the adverb
# does not entail the sentence without it ("presumably landing", "scarcely
# fighting"), or the adverb modifies a degree or a time rather than the manner.
NON_VERIDICAL_ADVERBS = {
    "presumably", "conjecturally", "allegedly", "supposedly", "apparently",
    "seemingly", "reportedly", "purportedly", "ostensibly", "arguably",
    "possibly", "probably", "potentially", "hypothetically", "theoretically",
    "putatively", "scarcely", "hardly", "barely", "rarely", "seldom", "almost",
    "nearly", "partly", "partially", "slightly", "imperfectly", "unclearly",
    "doubtfully", "questionably", "nominally", "falsely", "mistakenly",
    "wrongly", "vainly", "unsuccessfully", "insufficiently", "inadequately",
    "fictitiously", "merely", "only", "just", "even", "also", "still", "never",
}


DEGREE_OR_TEMPORAL_ADVERBS = {
    "extremely", "totally", "completely", "fully", "wholly", "entirely",
    "utterly", "highly", "awfully", "frightfully", "terribly", "dreadfully",
    "incredibly", "extraordinarily", "exceedingly", "enormously", "severely",
    "intolerably", "unacceptably", "insanely", "madly", "deucedly", "fairly",
    "largely", "mostly", "mainly", "chiefly", "essentially", "basically",
    "shortly", "previously", "formerly", "anciently", "eventually",
    "ultimately", "immediately", "instantly", "instantaneously", "recently",
    "lately", "momentarily", "occasionally", "frequently", "usually",
    "sometimes", "always", "currently", "subsequently", "initially",
    "originally", "finally", "consecutively", "temporarily", "briefly",
    "luckily", "unluckily", "fortunately", "unfortunately", "regrettably",
    "paradoxically", "naturally", "clearly", "obviously", "patently",
    "seriously", "genuinely", "truly", "really", "actually", "certainly",
    "surely", "blessedly", "hopefully", "thankfully", "admittedly",
}


# The modifier fillers are restricted to these hand-picked words: subsective
# adjectives that describe a person, an animal or an object as one could see it,
# and adverbs of manner that restrict the event ("slowly running" |= "running").
# WordNet's frequent adjectives are mostly quantity words, relational adjectives
# and technical terms that no caption puts in front of a person or an object.
CAPTION_ADJECTIVES = {
    "tall", "loud", "happy", "busy", "strange",
    "beautiful", "friendly", "huge", "nice", "dangerous", "famous", "eager",
    "pretty", "careful", "tiny", "powerful", "silent", "angry", "comfortable",
    "enormous", "excellent", "healthy", "uneasy", "curious", "funny",
    "proud", "wonderful", "expensive", "brave", "bearded", "skilled", "lucky",
    "delightful", "brilliant", "magnificent", "impressive", "unusual",
    "mysterious", "elderly", "young", "quiet", "sad", "noisy", "tired",
    "cheerful", "calm", "nervous", "thin", "muscular", "sleepy", "hungry",
    "excited", "shiny", "dirty", "clean", "wet", "dusty", "fancy", "ugly",
}


CAPTION_ADVERBS = {
    "slowly", "carefully", "quickly", "gradually", "softly", "swiftly",
    "deliberately", "firmly", "wildly", "loudly", "calmly", "desperately",
    "excitedly", "hastily", "thoroughly", "thoughtfully", "accurately",
    "anxiously", "furiously", "gently", "quietly", "sadly", "savagely",
    "angrily", "absently", "beautifully", "eagerly", "impatiently", "loosely",
    "neatly", "painfully", "steadily", "stubbornly", "coldly", "comfortably",
    "frantically", "grimly", "happily", "methodically", "nicely",
    "reluctantly", "stiffly", "vigorously", "violently", "abruptly", "rapidly",
    "repeatedly", "easily", "closely", "successfully", "elegantly", "clumsily",
    "cheerfully", "nervously", "playfully", "lazily", "proudly", "casually",
}


# Hypernyms that read as a non sequitur in a caption: abstract categories
# ("a red deterrent", "rocky tract", "a cone" -> "an artifact") and senses a
# caption never means.
ABSTRACT_HYPERNYMS = {
    "artifact", "tract", "assemblage", "instrumentation", "occurrence",
    "activity", "structure", "edifice", "acres", "berth", "region", "site",
    "scope", "concept", "existence", "utterance", "consciousness",
    "supernaturalism", "emptiness", "nourishment", "exertion", "constituent",
    "selection", "measurement", "deterrent", "opus", "messenger", "personnel",
    "example", "slab", "strategy", "imagination", "outlet", "organism",
    "commodity", "merchandise", "diversion", "agglomeration", "situation",
    "environment", "property", "attribute", "characteristic", "vertebrate",
    "aerosol", "wit", "art", "illustration", "gesture", "procedure",
    "obstruction", "facility", "repository", "artistry", "spatiality",
    "area", "vista",
}


BAD_HYPERNYM_PAIRS = {
    ("girl", "woman"), ("dame", "girl"), ("belle", "girl"), ("maiden", "girl"),
    ("flapper", "girl"), ("colt", "male"), ("male", "animal"),
    ("ladder", "stairs"), ("bud", "blossom"), ("weeds", "garment"),
    ("laundry", "garment"), ("toilet", "room"), ("shepherd", "clergyman"),
    ("punk", "felon"), ("suite", "opus"), ("self", "consciousness"),
    ("cow", "cattle"), ("beef", "cattle"), ("banana", "herb"),
    ("chopper", "grounder"), ("bogy", "aircraft"), ("pitcher", "ballplayer"),
    ("catcher", "infielder"), ("kale", "money"), ("chocolate", "beverage"),
    ("hardware", "munition"), ("candle", "lamp"), ("grill", "restaurant"),
    ("bourbon", "reactionary"), ("maria", "region"), ("corduroys", "trouser"),
    ("breeches", "trouser"), ("store", "outlet"), ("conveyor", "messenger"),
    ("dodge", "strategy"), ("easel", "tripod"), ("companion", "friend"),
    ("tablet", "slab"), ("expanse", "scope"), ("routine", "procedure"),
    ("sample", "example"), ("specimen", "example"), ("fig", "illustration"),
    ("jab", "gesture"), ("gem", "art"), ("cartoon", "wit"),
    ("chrysanthemum", "blossom"), ("larva", "animal"), ("bird", "vertebrate"),
    ("mammal", "vertebrate"), ("person", "organism"), ("hacker", "golfer"),
    ("copper", "metal"), ("seal", "stamp"), ("crane", "bird"),
    ("diamond", "jewel"), ("afternoon", "daytime"), ("evening", "daytime"),
    ("sleeping", "sleep"), ("alley", "street"), ("foreground", "vista"),
    ("sand", "dirt"), ("keyboard", "device"), ("limb", "extremity"),
    ("businessmen", "profession"), ("marathon", "task"), ("clay", "dirt"),
    ("driveway", "road"), ("mud", "dirt"), ("rider", "traveler"),
    ("sale", "merchandising"), ("groom", "participant"), ("skit", "playacting"),
    ("discussion", "communication"),
}


# Value-set members that do not exclude their siblings: a pink shirt can be a
# pastel shirt.
# Also dropped: words a swap puts into a slot they do not fit ("dressed in
# golden", "cooking snack", "a castanets"), and the metals, which in captions
# only occur in compounds ("cast iron" -> "cast mercury").
NON_EXCLUSIVE_VALUES = {
    "pastel", "golden", "snack", "castanets", "wooden", "square", "iron", "nickel", "mercury",
    "chromium", "sodium", "beryllium", "calcium", "zinc", "copper", "aluminum",
    "tungsten", "barium", "potassium", "tin",
}


# ===========================================================================
# MORPHOLOGY
# ===========================================================================
def _is_derived(stem: str, candidate: str) -> bool:
    """True when `candidate` looks like a negating derivation of `stem`.

    Deliberately strict. The Latinate prefixes produce far more false positives
    than true ones on raw strings, so this is only ever consulted for pairs
    WordNet has already certified as antonyms - at which point `in-` on
    `correct` is safe and `in-` on `corporation` never comes up, because
    corporation and incorporation are not antonyms.
    """
    stem, candidate = stem.lower(), candidate.lower()
    if stem in DERIVATION_BLOCKLIST or candidate in DERIVATION_BLOCKLIST:
        return False
    for prefix in NEGATING_PREFIXES:
        if not candidate.startswith(prefix):
            continue
        rest = candidate[len(prefix):]
        # in- assimilates: im-possible, ir-rational, il-legal. Allow the doubled
        # consonant form as well as the bare stem.
        if rest == stem or rest == stem[1:] and prefix[-1] == stem[0]:
            return len(stem) >= 4
    return False


def is_complementary_pair(x: str, y: str) -> bool:
    """One of the two must be a negating derivation of the other."""
    return _is_derived(x, y) or _is_derived(y, x)


# ===========================================================================
# WORDNET EXTRACTION
# ===========================================================================
@lru_cache(maxsize=1)
def _wordnet():
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")            # force the lazy loader to fail here
        return wn
    except Exception:
        return None


@lru_cache(maxsize=None)
def _usable_cached(word: str, pos: Optional[str], max_senses: int,
                   dominance: float) -> bool:
    """Memoised because the extraction passes revisit the same lemmas tens of
    thousands of times, and wn.synsets() is the expensive call in this file.
    Keyed on the arguments only - `wn` is a process-level singleton."""
    wn = _wordnet()
    if wn is None:
        return False
    all_senses = wn.synsets(word)
    if not all_senses or len(all_senses) > max_senses:
        return False
    if pos is not None:
        in_pos = wn.synsets(word, pos=pos)
        if not in_pos or len(in_pos) / len(all_senses) < dominance:
            return False
    return True


def _usable_lemma(word: str, wn, pos: Optional[str] = None,
                  max_senses: int = 6, dominance: float = 0.5) -> bool:
    """Reject anything a context-free swap would mangle.

    Three filters: the manual blocklist, an absolute sense-count cap, and a
    requirement that the intended part of speech accounts for at least half the
    word's senses. Without the last one, "light" (adjective) sails through on
    its adjective synsets while being overwhelmingly a noun in running text.
    """
    word = word.lower()
    if word in POLYSEMOUS or "_" in word or not word.isalpha() or len(word) < 3:
        return False
    return _usable_cached(word, pos, max_senses, dominance)


def _frequent(lemma, min_count: int) -> bool:
    try:
        return lemma.count() >= min_count
    except Exception:          # lemma counts missing from this WordNet build
        return False


def _dominant_sense(word: str, synset, wn, pos) -> bool:
    """The synset must be the word's FIRST (most frequent) sense in `pos`.
    A context-free swap will meet the word in its common sense, so any other
    sense produces nonsense: hat.n.02 is a role, bishop.n.02 a chess piece."""
    senses = wn.synsets(word, pos=pos)
    return bool(senses) and senses[0] == synset


def _swap_word_ok(word: str) -> bool:
    return (word not in POLYSEMOUS and "_" not in word and word.isalpha()
            and len(word) >= 3)


def _antonym_pairs(wn, *, max_pairs: int = 4000,
                   min_count: int = MIN_LEMMA_COUNT) -> tuple[list, list]:
    """Split WordNet's adjective antonymy into complementary and gradable.

    WordNet records antonymy between LEMMAS, not synsets, and it does not say
    whether a pair admits a middle. Morphology does, so that is what decides.
    Both lemmas must be SemCor-frequent and the synset must be the word's
    dominant adjective sense (this removes evitable/inevitable and the like).
    """
    complementary: set[tuple[str, str]] = set()
    gradable: set[tuple[str, str]] = set()

    for synset in wn.all_synsets(pos=wn.ADJ):
        for lemma in synset.lemmas():
            x = lemma.name().lower()
            if not _usable_lemma(x, wn, pos=wn.ADJ) or not _frequent(lemma, min_count):
                continue
            if not _dominant_sense(x, synset, wn, wn.ADJ):
                continue
            for anto in lemma.antonyms():
                y = anto.name().lower()
                if y == x or not _usable_lemma(y, wn, pos=wn.ADJ):
                    continue
                if not _frequent(anto, min_count):
                    continue
                if not _dominant_sense(y, anto.synset(), wn, wn.ADJ):
                    continue
                pair = (x, y) if x < y else (y, x)
                if is_complementary_pair(x, y):
                    complementary.add(pair)
                else:
                    gradable.add(pair)
        if len(complementary) + len(gradable) > max_pairs:
            break

    claimed = {w for pair in complementary for w in pair}
    gradable = {p for p in gradable if not (set(p) & claimed)}
    return sorted(complementary), sorted(gradable)


def _cohyponym_sets(wn, *, min_size: int = 2, max_size: int = 8,
                    min_count: int = MIN_LEMMA_COUNT,
                    categories=EXCLUSIVE_CATEGORIES) -> list[list[str]]:
    """Sibling nouns under a WHITELISTED hypernym: exclusive, not exhaustive.

    Only categories in EXCLUSIVE_CATEGORIES, only lemmas whose dominant
    noun sense is the sibling synset, only SemCor-frequent lemmas. Large
    categories are chunked into sets of at most `max_size` so no set is
    dominated by rare members.
    """
    out: list[list[str]] = []
    seen: set[frozenset] = set()
    for name in categories:
        try:
            parent = wn.synset(name)
        except Exception:
            print(f"  value sets: category {name} not in this WordNet, skipped")
            continue
        siblings: list[str] = []
        for child in parent.hyponyms():
            for lemma in child.lemmas():
                w = lemma.name().lower()
                if not _swap_word_ok(w) or not _frequent(lemma, min_count):
                    continue
                if not _dominant_sense(w, child, wn, wn.NOUN):
                    continue
                if w not in siblings:
                    siblings.append(w)
                break
        for i in range(0, len(siblings), max_size):
            chunk = siblings[i:i + max_size]
            if len(chunk) < min_size:
                continue
            key = frozenset(chunk)
            if key not in seen:
                seen.add(key)
                out.append(chunk)
    return out


def _hypernym_pairs(wn, *, max_pairs: int = 3000, min_depth: int = 4,
                    min_count: int = MIN_LEMMA_COUNT) -> list[tuple[str, str]]:
    """(specific, general) with specific |= general, one hypernym step.

    Both words in their dominant noun sense and SemCor-frequent, and the general
    term at depth >= `min_depth` in the noun hierarchy, so that no word is
    replaced by a top-level category (group -> abstraction).
    """
    out: set[tuple[str, str]] = set()
    for synset in wn.all_synsets(pos=wn.NOUN):
        if synset.instance_hypernyms():
            continue
        specific = None
        for lemma in synset.lemmas():
            w = lemma.name().lower()
            if (_usable_lemma(w, wn, pos=wn.NOUN) and _frequent(lemma, min_count)
                    and _dominant_sense(w, synset, wn, wn.NOUN)):
                specific = w
                break
        if specific is None:
            continue
        for parent in synset.hypernyms():
            if parent.min_depth() < min_depth:
                continue
            general = None
            for lemma in parent.lemmas():
                w = lemma.name().lower()
                if (_usable_lemma(w, wn, pos=wn.NOUN) and _frequent(lemma, min_count)
                        and _dominant_sense(w, parent, wn, wn.NOUN)):
                    general = w
                    break
            if general and general != specific:
                out.add((specific, general))
        if len(out) >= max_pairs:
            break
    return sorted(out)


def _modifier_fillers(wn, *, n: int = 60,
                      min_count: int = MIN_FILLER_COUNT) -> tuple[list[str], list[str]]:
    """Subsective adjectives and manner adverbs for the modifier generator.

      - SemCor count >= `min_count`, ranked by count, top n*4 kept
      - adjectives: NON_INTERSECTIVE_ADJECTIVES excluded
      - adverbs: must end in -ly AND have an adjective pertainym (a manner
        adverb derived from an adjective), and must not be non-veridical,
        degree, temporal or speaker-oriented
    """
    adj_counts: dict[str, int] = {}
    for synset in wn.all_synsets(pos=wn.ADJ):
        for lemma in synset.lemmas():
            w = lemma.name().lower()
            if w in NON_INTERSECTIVE_ADJECTIVES or not _usable_lemma(w, wn, pos=wn.ADJ):
                continue
            c = lemma.count() if _frequent(lemma, min_count) else 0
            if c:
                adj_counts[w] = max(adj_counts.get(w, 0), c)
    adv_counts: dict[str, int] = {}
    for synset in wn.all_synsets(pos=wn.ADV):
        for lemma in synset.lemmas():
            w = lemma.name().lower()
            if not w.endswith("ly") or not _usable_lemma(w, wn, pos=wn.ADV):
                continue
            if w in NON_VERIDICAL_ADVERBS or w in DEGREE_OR_TEMPORAL_ADVERBS:
                continue
            if not lemma.pertainyms():
                continue
            c = lemma.count() if _frequent(lemma, min_count) else 0
            if c:
                adv_counts[w] = max(adv_counts.get(w, 0), c)
    adjectives = sorted(adj_counts, key=lambda w: (-adj_counts[w], w))[: n * 4]
    adverbs = sorted(adv_counts, key=lambda w: (-adv_counts[w], w))[: n * 4]
    return adjectives, adverbs


# A negating prefix does not make a contradictory. "happy/unhappy",
# "accurate/inaccurate", "similar/dissimilar" and "attractive/unattractive" all
# admit a middle - something can be neither - so swapping them gives a
# contrary (ALTERNATION), not NEGATION. The pairs that really are exhaustive
# are classificatory: participles (armed/unarmed, paid/unpaid, detected) and
# modal -able/-ible adjectives (audible, breakable, possible), minus the
# evaluative -able words, which are gradable like any other evaluation.
CLASSIFICATORY_SUFFIXES = ("ed", "able", "ible")


EVALUATIVE_ABLE = {
    "acceptable", "agreeable", "comfortable", "reasonable", "desirable",
    "fashionable", "favorable", "favourable", "respectable", "honorable",
    "honourable", "charitable", "suitable", "profitable", "reliable",
    "dependable", "likeable", "likable", "pleasurable", "enjoyable",
    "remarkable", "considerable", "valuable", "adaptable", "approachable",
    "sociable", "amiable", "capable", "able", "admirable", "advisable",
    "presentable", "palatable", "tolerable", "bearable", "credible",
    "forgivable", "excitable", "changeable", "predictable", "noticeable",
    "affordable", "memorable", "sensible", "responsible", "flexible",
    "accessible", "ashamed", "concerned", "convinced", "sophisticated",
    "civilized", "dignified", "qualified", "motivated", "interested",
    "educated", "experienced", "informed", "inspired", "talented",
}


def _stem_of(x: str, y: str) -> str:
    if _is_derived(x, y):
        return x
    if _is_derived(y, x):
        return y
    return min(x, y, key=len)


def split_contradictories(pairs):
    """Return (complementary, demoted_to_gradable). Hand-curated pairs are
    kept as they are; they were checked one by one."""
    curated = {tuple(sorted(p)) for p in CURATED_COMPLEMENTARY}
    keep, demoted = [], []
    for pair in pairs:
        pair = tuple(sorted(pair))
        stem = _stem_of(*pair).lower()
        if pair in curated or (stem.endswith(CLASSIFICATORY_SUFFIXES)
                               and stem not in EVALUATIVE_ABLE):
            keep.append(pair)
        else:
            demoted.append(pair)
    return keep, demoted


def filter_fillers(adjectives, adverbs):
    """The blocklists, applied to the curated entries and the cache alike. Only
    caption words survive
    (CAPTION_ADJECTIVES / CAPTION_ADVERBS); every word of those lists is a
    filler whether or not the cache has it."""
    adjectives = sorted({w for w in adjectives if w.lower() in CAPTION_ADJECTIVES}
                        | CAPTION_ADJECTIVES)
    adverbs = sorted({w for w in adverbs if w.lower() in CAPTION_ADVERBS}
                     | CAPTION_ADVERBS)
    adjectives = [w for w in adjectives if w.lower() not in NON_INTERSECTIVE_ADJECTIVES]
    adverbs = [w for w in adverbs if w.lower() not in NON_VERIDICAL_ADVERBS
               and w.lower() not in DEGREE_OR_TEMPORAL_ADVERBS]
    return adjectives, adverbs


def filter_hypernyms(pairs):
    """Drop abstract targets and wrong-sense pairs."""
    return [(a, b) for a, b in pairs
            if b.lower() not in ABSTRACT_HYPERNYMS
            and (a.lower(), b.lower()) not in BAD_HYPERNYM_PAIRS]


# ===========================================================================
# CACHE
# ===========================================================================
def build_cache(path: Path, *, verbose: bool = True) -> dict:
    wn = _wordnet()
    if wn is None:
        raise RuntimeError(
            "NLTK WordNet is not importable. Install it and fetch the corpus on a "
            "machine with internet:\n"
            "    pip install nltk\n"
            "    python -c \"import nltk; nltk.download('wordnet'); "
            "nltk.download('omw-1.4')\"")
    if verbose:
        print("extracting from WordNet (a minute or two) ...")
    complementary, gradable = _antonym_pairs(wn)
    value_sets = _cohyponym_sets(wn)
    hypernyms = _hypernym_pairs(wn)
    adjectives, adverbs = _modifier_fillers(wn)
    payload = {
        "complementary": [list(p) for p in complementary],
        "gradable": [list(p) for p in gradable],
        "value_sets": value_sets,
        "hypernyms": [list(p) for p in hypernyms],
        "adjectives": adjectives,
        "adverbs": adverbs,
        "version": CACHE_VERSION,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    if verbose:
        print(f"wrote {path}")
        for key, value in payload.items():
            print(f"  {key:<14} {len(value)}")
        print("  complementary examples: "
              + ", ".join(f"{a}/{b}" for a, b in complementary[:8]))
        print("  gradable examples:      "
              + ", ".join(f"{a}/{b}" for a, b in gradable[:8]))
        print("  hypernym examples:      "
              + ", ".join(f"{a}<{b}" for a, b in hypernyms[:8]))
    return payload


def load_cache(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != CACHE_VERSION:
        raise SystemExit(f"{path} has version {payload.get('version')}, need {CACHE_VERSION}")
    return payload


# ===========================================================================
# DISJOINT TRAIN / DEV SPLIT
# ===========================================================================
def _split_pairs(pairs: list[tuple[str, str]], rng: random.Random
                 ) -> tuple[list, list]:
    """Split so that no WORD appears on both sides, not merely no pair.

    Splitting pairs alone leaks: `legal/illegal` in train and `illegal/lawful`
    in dev share a surface form, and a model that memorised the first gets the
    second for free. Words are assigned to a side first, then a pair goes to a
    side only if both its members are already there.
    """
    words = sorted({w for pair in pairs for w in pair})
    rng.shuffle(words)
    half = len(words) // 2
    left, right = set(words[:half]), set(words[half:])
    a = [p for p in pairs if p[0] in left and p[1] in left]
    b = [p for p in pairs if p[0] in right and p[1] in right]
    return a, b


def _split_sets(sets: list[list[str]], rng: random.Random) -> tuple[list, list]:
    words = sorted({w for s in sets for w in s})
    rng.shuffle(words)
    half = len(words) // 2
    left, right = set(words[:half]), set(words[half:])
    a = [[w for w in s if w in left] for s in sets]
    b = [[w for w in s if w in right] for s in sets]
    return [s for s in a if len(s) >= 2], [s for s in b if len(s) >= 2]


def build_lexicons(seed: int = 7, cache: Path = paths.LEXICON) -> tuple[Lexicon, Lexicon]:
    """Return (train, dev) lexicons that share no surface form at all."""
    rng = random.Random(seed)
    payload = load_cache(cache)

    complementary = list(CURATED_COMPLEMENTARY)
    gradable = list(CURATED_GRADABLE)
    value_sets = list(CURATED_VALUE_SETS)
    hypernyms = list(CURATED_HYPERNYMS)
    adjectives = list(CURATED_ADJECTIVES_A + CURATED_ADJECTIVES_B)
    adverbs = list(CURATED_ADVERBS_A + CURATED_ADVERBS_B)

    complementary += [tuple(p) for p in payload["complementary"]]
    gradable += [tuple(p) for p in payload["gradable"]]
    value_sets += payload["value_sets"]
    hypernyms += [tuple(p) for p in payload["hypernyms"]]
    adjectives += payload["adjectives"]
    adverbs += payload["adverbs"]

    complementary = sorted({tuple(sorted(p)) for p in complementary})
    complementary, demoted = split_contradictories(complementary)
    gradable = list(gradable) + demoted
    gradable = sorted({tuple(sorted(p)) for p in gradable if set(p).isdisjoint(
        {w for q in complementary for w in q})})
    hypernyms = filter_hypernyms(sorted(set(hypernyms)))
    value_sets = [[v for v in vs if v.lower() not in NON_EXCLUSIVE_VALUES]
                  for vs in value_sets]
    adjectives = sorted(set(adjectives))
    adverbs = sorted(set(adverbs))
    adjectives, adverbs = filter_fillers(adjectives, adverbs)

    t_comp, d_comp = _split_pairs(complementary, rng)
    t_grad, d_grad = _split_pairs(gradable, rng)
    t_vals, d_vals = _split_sets(value_sets, rng)
    t_hyp, d_hyp = _split_pairs(hypernyms, rng)

    rng.shuffle(adjectives)
    rng.shuffle(adverbs)
    t_adj, d_adj = adjectives[::2], adjectives[1::2]
    t_adv, d_adv = adverbs[::2], adverbs[1::2]

    train = Lexicon("train", list(TRAIN_FRAMES), t_comp, t_grad, t_vals, t_hyp,
                    t_adj, t_adv)
    dev = Lexicon("dev", list(DEV_FRAMES), d_comp, d_grad, d_vals, d_hyp,
                  d_adj, d_adv)
    enforce_disjoint(train, dev)
    return train, dev


def enforce_disjoint(train: Lexicon, dev: Lexicon) -> None:
    """Trim rather than assert.

    The curated tables and the WordNet output are merged, so an overlap here is
    a data accident, not a programming error - failing the whole build over one
    shared adjective would be the wrong response. Frames must be disjoint
    though: those are hand-written and a collision means someone edited one of
    the two lists carelessly.
    """
    shared_frames = set(train.frames) & set(dev.frames)
    assert not shared_frames, f"train/dev share frames: {shared_frames}"

    train_words = train.vocabulary()

    def clean_pairs(pairs):
        return [p for p in pairs if not (set(w.lower() for w in p) & train_words)]

    dev.complementary = clean_pairs(dev.complementary)
    dev.gradable = clean_pairs(dev.gradable)
    dev.hypernyms = clean_pairs(dev.hypernyms)
    dev.value_sets = [[v for v in s if v.lower() not in train_words]
                      for s in dev.value_sets]
    dev.value_sets = [s for s in dev.value_sets if len(s) >= 2]
    dev.adjectives = [w for w in dev.adjectives if w.lower() not in train_words]
    dev.adverbs = [w for w in dev.adverbs if w.lower() not in train_words]

    leftover = train.vocabulary() & dev.vocabulary()
    assert not leftover, f"train/dev still share: {sorted(leftover)[:10]}"



def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build-cache"])
    ap.parse_args()
    build_cache(paths.LEXICON)


if __name__ == "__main__":
    main()
