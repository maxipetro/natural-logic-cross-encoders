"""Build the natural part of the training corpus: data/builds/natural/{train,dev,test}.jsonl.

    python -m natural_logic.data.build

Input: the annotated natural pairs (natural_logic.data.natural), PAWS-Wiki, the SNLI and
SICK caption sentences and the lexicon. Steps, each drawing from one seeded random
generator (dev from its own, so that dev does not depend on train):

  1. the natural pairs. Train keeps every pair except one identical to a SICK TRIAL
     or TEST pair; dev and test also leave out questions and pairs over 96 tokens.
     An LLM answer inside the human set is the label, otherwise the forced label
     (the load-time label policy re-reads every row, natural_logic.data.label_policy).
     Dev: MNLI dev-matched (its first 3,000 pairs), SICK TRIAL and PAWS dev.
  2. PAWS-Wiki paraphrases and argument swaps (natural_logic.data.paws).
  3. modifier rows from SICK train (natural_logic.data.modifiers).
  4. manufactured rows (natural_logic.data.manufacture).
  5. negation distractors of the natural pairs (natural_logic.data.distractors).
  6. dev pairs sharing a sentence with train are dropped (SICK TRIAL excepted: it
     shares sentences with SICK TRAIN by design), and train pairs identical to a
     SICK TRIAL or TEST pair.
  7. duplicates and degenerate pairs (both sides the same) are dropped; of two
     copies with different labels the one from the higher-priority source stays.
  8. dev and test get the converse (b, a) of every pair.

Every row carries the keys of ROW_KEYS (the published schema, README).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .. import paths
from ..jsonl import iter_jsonl
from ..relations import CONVERSE, RELATIONS
from .distractors import negation_distractors
from .lexicon import build_lexicons
from .manufacture import caption_pool, manufacture
from .modifiers import modifier_pairs
from .pair import Pair
from .paws import from_paws_tsv
from .sentences import register_common_words
from .text import normalise_text, pair_key

SEED = 7
MNLI_DEV_PAIRS = 3000
PAWS_DEV_PAIRS = 3000
PAWS_NEGATIVE_RATIO = 0.5
MODIFIERS_PER_CLASS = 10000
MANUFACTURE_PER_CLASS, MANUFACTURE_DEV_PER_CLASS = 24000, 1200
ENTRY_CAP = 0.05        # no lexicon entry makes more than 5% of its route's rows
DISTRACTORS = 12000
TRAIN_FLAGS = {"leaked"}
EVAL_FLAGS = {"leaked", "question", "long96"}

KIND_OF_SET = {
    (0, 1): "entail",            # equivalence, forward
    (3, 4): "contra",            # negation, alternation
    (2, 5, 6): "neutral",        # reverse, cover, independence
    (5, 6): "neutral",           # SICK: cover, independence
    (0, 1, 2): "mrpc",           # equivalence, forward, reverse
}
ROW_KEYS = ("a", "b", "relation", "relation_set", "forced", "label_source", "human",
            "human_set", "llm", "set_kind", "llm_verdict", "base_label_source",
            "swapped", "source", "weight")
# which copy of a pair stays when two sources disagree on its label
SOURCE_PRIORITY = ["sick", "mrpc", "paws", "paws-swap", "mnli", "mnli-dev", "lingnli",
                   "wanli", "anli", "modif-self", "modif-cross", "manuf-neg", "manuf-hyper",
                   "manuf-alt", "manuf-cover", "manuf-fwd", "distract-eq", "distract-contra",
                   "distract-ind1", "distract-ind2"]


def read_natural() -> dict:
    """The annotated natural pairs as Pairs: train, dev (MNLI dev-matched), sick_dev
    (SICK TRIAL), test, and the SICK pairs and sentences held out of training."""
    out = {"train": [], "dev": [], "sick_dev": [], "test": [],
           "held_pairs": set(), "held_sentences": set()}
    n_mnli_dev = 0
    for r in iter_jsonl(paths.ANNOTATED):
        group = r["source"].split(":")[0]
        if group == "sick" and r["split"] != "train":
            out["held_pairs"].add(pair_key(r["a"], r["b"]))
            out["held_sentences"].update(normalise_text(t) for t in (r["a"], r["b"]))
        if (TRAIN_FLAGS if r["split"] == "train" else EVAL_FLAGS) & set(r["flags"]):
            continue
        rel_set = tuple(sorted(RELATIONS.index(x) for x in r["relation_set"]))
        forced = RELATIONS.index(r["forced"])
        llm = r.get("llm")
        kind = verdict = None
        rel, rset = forced, ()
        if len(rel_set) > 1:
            kind, rset = KIND_OF_SET[rel_set], rel_set
            if llm == "unsure":
                verdict = "unsure"
            elif RELATIONS.index(llm) in rel_set:
                verdict, rel = "inside", RELATIONS.index(llm)
            else:
                verdict = llm
        label_source = ("human" if len(rel_set) == 1 else
                        "llm" if verdict == "inside" else "forced")
        p = Pair(r["a"], r["b"], rel, source=r["source"], weight=r["weight"], rel_set=rset,
                 group_rel=forced, label_source=label_source, human=r["human"], llm=llm,
                 human_set=rel_set, set_kind=kind, llm_verdict=verdict)
        if r["split"] == "test":
            out["test"].append(p)
        elif r["split"] == "train":
            out["train"].append(p)
        elif group == "sick":
            out["sick_dev"].append(p)
        elif n_mnli_dev < MNLI_DEV_PAIRS:
            n_mnli_dev += 1
            out["dev"].append(p)
    return out


def _priority(source: str) -> int:
    key = source.split(":")[0].split("/")[0]
    return SOURCE_PRIORITY.index(key) if key in SOURCE_PRIORITY else len(SOURCE_PRIORITY)


def deduplicate(pairs: list[Pair], label: str) -> list[Pair]:
    """Drop pairs whose sides are the same up to case and punctuation, and repeated
    pairs (keyed order-free: (A, B, forward) and (B, A, reverse) are one fact). Of
    two copies with different labels, the higher-priority source stays."""
    best: dict[tuple[str, str], Pair] = {}
    identical = conflicts = duplicates = 0

    def skeleton(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    for p in sorted(pairs, key=lambda q: _priority(q.source)):
        a, b = normalise_text(p.a), normalise_text(p.b)
        if skeleton(a) == skeleton(b):
            identical += 1
            continue
        key, rel = ((a, b), p.rel) if a <= b else ((b, a), CONVERSE[p.rel])
        kept = best.get(key)
        if kept is None:
            best[key] = p
        elif kept.rel != (rel if normalise_text(kept.a) <= normalise_text(kept.b)
                          else CONVERSE[rel]):
            conflicts += 1
        else:
            duplicates += 1
    print(f"  {label}: dropped {identical} degenerate, {conflicts} conflicting, "
          f"{duplicates} duplicate pairs")
    return list(best.values())


def published_row(p: Pair, base_sources: dict) -> dict:
    if p.group_rel is not None:
        forced = RELATIONS[p.group_rel]
    else:   # a rule row, or a derived row whose forced label is undetermined
        forced = None if p.base else RELATIONS[p.rel]
    return {"a": p.a, "b": p.b, "relation": RELATIONS[p.rel],
            "relation_set": [RELATIONS[r] for r in (p.rel_set or (p.rel,))],
            "forced": forced, "label_source": p.label_source or "rule", "human": p.human,
            "human_set": [RELATIONS[r] for r in p.human_set] if p.human_set else None,
            "llm": p.llm, "set_kind": p.set_kind, "llm_verdict": p.llm_verdict,
            "base_label_source": base_sources.get(p.base) if p.base else None,
            "swapped": p.swapped, "source": p.source, "weight": p.weight}


def write(path: Path, pairs: list[Pair], base_sources: dict) -> None:
    """Both sides normalised; a pair that normalisation makes degenerate is left out."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            a, b = normalise_text(p.a), normalise_text(p.b)
            if a and b and a != b:
                f.write(json.dumps(published_row(p._replace(a=a, b=b), base_sources)) + "\n")
                n += 1
    print(f"  {path}: {n} pairs")


def main():
    rng = random.Random(SEED)
    dev_rng = random.Random(SEED + 1_000_003)
    train_lex, dev_lex = build_lexicons(SEED)

    nat = read_natural()
    train, dev, test = nat["train"], nat["dev"], nat["test"]
    train += from_paws_tsv(paths.RAW / "paws_wiki" / "train.tsv",
                           negative_ratio=PAWS_NEGATIVE_RATIO)
    dev += from_paws_tsv(paths.RAW / "paws_wiki" / "dev.tsv", PAWS_DEV_PAIRS,
                         negative_ratio=PAWS_NEGATIVE_RATIO)
    # every generator reads these snapshots, never another generator's output
    mined_train, mined_dev = list(train), list(dev)

    sick_train = [s for p in mined_train if p.source == "sick" for s in (p.a, p.b)]
    captions_train = caption_pool(paths.RAW / "snli_1.0_train.jsonl", nat["held_sentences"],
                                  "train", extra=sick_train)
    captions_dev = caption_pool(paths.RAW / "snli_1.0_dev.jsonl",
                                nat["held_sentences"] | set(captions_train), "dev")
    register_common_words(t for p in mined_train + mined_dev for t in (p.a, p.b))

    train += modifier_pairs(mined_train, train_lex, rng, MODIFIERS_PER_CLASS, "train")
    train += manufacture(mined_train, train_lex, rng, MANUFACTURE_PER_CLASS,
                         entry_cap_frac=ENTRY_CAP, caption_sentences=captions_train)
    dev += manufacture(mined_dev, dev_lex, dev_rng, MANUFACTURE_DEV_PER_CLASS,
                       entry_cap_frac=ENTRY_CAP, caption_sentences=captions_dev)
    train += negation_distractors(mined_train, train_lex, rng, DISTRACTORS)
    dev += negation_distractors(mined_dev, dev_lex, dev_rng, DISTRACTORS // 5)

    train_sentences = {p.a for p in train} | {p.b for p in train}
    dev = [p for p in dev if p.a not in train_sentences and p.b not in train_sentences]
    dev += nat["sick_dev"]
    train = [p for p in train if pair_key(p.a, p.b) not in nat["held_pairs"]]

    train = deduplicate(train, "train")
    dev = deduplicate(dev, "dev")
    dev += [p.converse() for p in dev]
    rng.shuffle(train)
    rng.shuffle(dev)
    base_sources = {(p.a, p.b): p.label_source for p in mined_train + mined_dev
                    if p.label_source}
    out = paths.BUILDS / "natural"
    write(out / "train.jsonl", train, base_sources)
    write(out / "dev.jsonl", dev, base_sources)
    test = deduplicate(test, "test")
    test += [p.converse() for p in test]
    rng.shuffle(test)
    write(out / "test.jsonl", test, base_sources)


if __name__ == "__main__":
    main()
