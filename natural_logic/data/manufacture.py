"""Manufactured pairs: lexical swaps and negations of single sentences.

    negation      (A, not-A)         an antonym swap where possible, else "not" or a frame
    alternation   (A, A')            a gradable antonym or a rival co-hyponym
    cover         (not-A, not-A')    the denials of two contraries
    forward       (A, A_general)     a hypernym, with no negation cue
    forward       (A, not-A')        A excludes A', but not conversely

The swaps run on caption sentences (SICK train and SNLI premises), where the
scene reading they assume holds; negation runs on any single corpus sentence.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional

from ..relations import ALTERNATION, COVER, FORWARD, NEGATION
from . import modifiers as MM
from .lexicon import Lexicon
from .pair import Pair
from .sentences import (_has_negation_cue, _single_clause, _swap_context_ok, frame_negation,
                        negate, semantic_alternation, swap_index)
from .text import clean_markup, normalise_text, one_sentence


def caption_pool(path: Path, exclude: set[str], side: str,
                 extra: Optional[list[str]] = None) -> list[str]:
    """Caption-like sentences for the swap generators: `extra` (SICK) first,
    then the premises of an SNLI-format file. Only sentences are taken; the
    SNLI pairs and labels are never used. Kept: single sentences the modifier
    analyser accepts (caption shape), not in `exclude`. Order is file order,
    so the pool is the same in every process."""
    seen, out, skipped = set(), [], 0
    def add(text: str) -> None:
        nonlocal skipped
        text = normalise_text(clean_markup(text))
        if not text or text in seen:
            return
        seen.add(text)
        if text in exclude or not one_sentence(text, 30) or not MM.is_simple(text):
            skipped += 1
            return
        out.append(text)
    for text in extra or ():
        add(text)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            add(row.get("sentence1") or row.get("premise") or "")
    print(f"  caption pool ({side}): {len(out)} sentences from "
          f"{len(extra or ())} SICK + {path.name} premises ({skipped} rejected)")
    return out


def manufacture(pairs: list[Pair], lex: Lexicon, rng: random.Random,
                per_class: int, entry_cap_frac: float = 0.15,
                caption_sentences: Optional[list[str]] = None) -> list[Pair]:
    """Generate the classes natural corpora do not supply, using `lex` only.

    NEGATION      (A, not-A)      - antonym swap where possible, else syntactic
    ALTERNATION   (A, A')         - gradable antonym or rival co-hyponym
    COVER         (not-A, not-A') - denials of two contraries
    FORWARD       (A, A_general)  - hypernym substitution, NO negation cue
    FORWARD       (A, not-A')     - A excludes A', but not conversely

    `caption_sentences`: the lexical-swap routes (hypernym, alternation,
    cover, A/not-A' forward) run on these instead of the corpus sentences. The
    swaps assume a caption-like scene ("A woman in a blue shirt ..."); on news
    and fiction text they hit idioms, titles and word senses ("Kodak was a dog
    with a bone" -> "fox", "the color purple" -> "green").
    Negation (A, not-A) is valid on any single sentence and keeps the corpus
    sentences.
    """
    out: list[Pair] = []
    # insertion order, not set order: the shuffle below must see the same list
    # in every process (set order depends on PYTHONHASHSEED)
    sentences = list(dict.fromkeys(s for p in pairs for s in (p.a, p.b)
                                   if one_sentence(s)))
    rng.shuffle(sentences)
    if caption_sentences is None:
        swap_sentences = sentences
    else:
        swap_sentences = list(dict.fromkeys(caption_sentences))
        rng.shuffle(swap_sentences)

    # No single lexicon entry may produce more than `entry_cap_frac` of the rows
    # of its route (hypernym rows; swap rows, which also feed cover and the
    # A / not-A' forward rows). Without it a common word swamps the class and
    # the model learns that entry rather than the relation. The loops are rerun
    # from the same random state with a lower cap until every entry is within
    # that share of the rows actually made (or 10 rows).
    index = swap_index(lex)

    def route(method: str) -> str:
        if method.startswith("hyper:"):
            return "hyper"
        return "swap" if method.startswith(("value:", "gradable:")) else "neg"

    neg_used: Counter = Counter()
    neg_cap = max(1, int(per_class * entry_cap_frac))

    def neg_usable(method: str) -> bool:
        return method == "syntactic" or neg_used[method] < neg_cap

    for s in sentences:
        if len(out) >= per_class:
            break
        neg, method = negate(s, lex, rng, usable=neg_usable)
        if neg and neg.lower() != s.lower() and neg_usable(method):
            if method != "syntactic":
                neg_used[method] += 1
            out.append(Pair(s, neg, NEGATION, source=f"manuf-neg/{lex.name}/{method}"))

    def swaps(caps: dict) -> tuple[list[Pair], Counter, dict]:
        used: Counter = Counter()
        rows: list[Pair] = []

        def usable(method: str) -> bool:
            """Checked BEFORE the swap is attempted, not after, so a capped
            entry is skipped while candidates remain and a common word no
            longer blocks every sentence that contains it."""
            return used[method] < caps[route(method)]

        # ---- FORWARD by subsumption, with no negation anywhere ------------
        hyper_made = 0
        hyper_target = per_class // 2
        for s in swap_sentences:
            if hyper_made >= hyper_target:
                break
            if _has_negation_cue(s):
                continue          # under negation the entailment runs the other way
            got = MM.op_hypernym(s, index.for_hypernym(s), rng)
            if got is None or got.relation != FORWARD or not usable(got.tag):
                continue
            used[got.tag] += 1
            rows.append(Pair(s, got.text, FORWARD,
                             source=f"manuf-hyper/{lex.name}/{got.tag}"))
            hyper_made += 1

        alt_made = cover_made = fwd_made = 0
        for s in swap_sentences:
            if alt_made >= per_class and cover_made >= per_class:
                break
            got = semantic_alternation(s, index, rng, usable)
            if not got:
                continue
            other, method = got

            if other.strip().lower() == s.strip().lower() or not usable(method):
                continue
            if not _single_clause(s) or not _swap_context_ok(s, method):
                continue
            used[method] += 1
            if alt_made < per_class:
                rows.append(Pair(s, other, ALTERNATION,
                                 source=f"manuf-alt/{lex.name}/{method}"))
                alt_made += 1

            # Deny both halves of a contrary pair -> subcontrary. Cannot both
            # be false (that would make both values hold); can both be true (a
            # third value does).
            if cover_made < per_class:
                na = frame_negation(s, lex, rng)
                nb = frame_negation(other, lex, rng)
                if na and nb and na.strip().lower() != nb.strip().lower():
                    rows.append(Pair(na, nb, COVER, source=f"manuf-cover/{lex.name}"))
                    cover_made += 1

            # A excludes A', but denying A' does not give you A back.
            if fwd_made < per_class // 2:
                nb = frame_negation(other, lex, rng)
                if nb:
                    rows.append(Pair(s, nb, FORWARD, source=f"manuf-fwd/{lex.name}"))
                    fwd_made += 1
        return rows, used, {"hyper": hyper_made, "swap": alt_made}

    caps = {"hyper": max(1, int(per_class * entry_cap_frac)),
            "swap": max(1, int(per_class * entry_cap_frac))}
    state = rng.getstate()
    for _ in range(100):
        rng.setstate(state)
        rows, used, made = swaps(caps)
        over = {}
        for r, n_rows in made.items():
            # The floor keeps small runs (dev) from being cut to one row per
            # entry.
            limit = max(10, int(entry_cap_frac * n_rows))
            if max((n for m, n in used.items() if route(m) == r), default=0) > limit:
                over[r] = min(caps[r] - 1, limit)
        if not over:
            break
        caps.update(over)
    print(f"  manufacture ({lex.name}): entry caps {caps} -> {made['hyper']} "
          f"hypernym, {made['swap']} swap rows")
    return out + rows


# How a relation r(A, B) projects when sentences are negated (MacCartney):
# negating A gives r(not-A, B) = join(negation, r); negating both flips the
# containments and swaps alternation with cover. Contraposition (not-B, not-A)
