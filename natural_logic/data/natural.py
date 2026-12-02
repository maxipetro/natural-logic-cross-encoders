"""Every natural pair in one file, with its human label set and the LLM's answer.

    python -m natural_logic.data.natural collect   # raw corpora -> data/natural/pairs.jsonl
    python -m natural_logic.data.natural merge     # + the LLM's answers -> data/natural/annotated.jsonl

The annotation and the build must see the same pairs with the same text, so the raw
corpora are read once, here: the text is repaired, the human verdict becomes the set
of relations it allows (and its forced label), and every pair gets its split.

    train  SICK TRAIN, MNLI train, WANLI train, LingNLI train, ANLI train, MRPC train
    dev    SICK TRIAL, MNLI dev-matched
    test   SICK TEST, MNLI dev-mismatched, WANLI test, LingNLI dev, ANLI test

    human verdict                  label set                          forced label
    NLI entailment                 equivalence, forward               forward
    NLI contradiction              negation, alternation              alternation
    NLI neutral                    reverse, cover, independence       independence
    SICK, a contradiction          negation, alternation              alternation
    SICK, neutral both ways        cover, independence                independence
    SICK, entails both ways        equivalence (definite)
    SICK, entails one way          forward / reverse (definite)
    MRPC paraphrase                equivalence, forward, reverse      equivalence

Nothing is filtered here. Three flags record what the build may leave out: `question`
(a side ends in "?", which has no truth value), `long96` (the pair is longer than the
96 tokens the models read) and `leaked` (a train pair identical to a SICK TRIAL or
TEST pair).

The LLM (gpt-6-luna) annotated every pair whose label set has several members, once
per text pair and set, in four pools by kind of set (entail, contra, neutral, mrpc).
Its answers are shipped in data/llm/annotation/<kind>.jsonl.gz as (pool id, label);
`merge` rebuilds the pools to attach them (natural_logic.llm.annotate made them).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

from .. import paths
from ..jsonl import iter_jsonl, read_jsonl, write_jsonl
from .text import pair_key, repair

R = paths.RAW
NLI_FILES = [   # (corpus, split, file, source tag)
    ("mnli", "train", "multinli_1.0_train.jsonl", "mnli"),
    ("mnli", "dev", "multinli_1.0_dev_matched.jsonl", "mnli-dev"),
    ("mnli", "test", "multinli_1.0_dev_mismatched.jsonl", "mnli-mismatched"),
    ("wanli", "train", "wanli/train.jsonl", "wanli"),
    ("wanli", "test", "wanli/test.jsonl", "wanli-test"),
    ("lingnli", "train", "lingnli/train.jsonl", "lingnli"),
    ("lingnli", "test", "lingnli/dev.jsonl", "lingnli-dev"),
    ("anli", "train", "anli/train.jsonl", "anli"),
    ("anli", "test", "anli/test.jsonl", "anli-test"),
]
NLI_SETS = {"entailment": ["equivalence", "forward"],
            "contradiction": ["negation", "alternation"],
            "neutral": ["reverse", "cover", "independence"]}
NLI_FORCED = {"entailment": "forward", "contradiction": "alternation", "neutral": "independence"}
SICK_SPLIT = {"TRAIN": "train", "TRIAL": "dev", "TEST": "test"}
# (A -> B, B -> A) -> (forced label, label set)
SICK_LABELS = {
    ("entails", "entails"): ("equivalence", ["equivalence"]),
    ("entails", "neutral"): ("forward", ["forward"]),
    ("neutral", "entails"): ("reverse", ["reverse"]),
    ("neutral", "neutral"): ("independence", ["cover", "independence"]),
    ("contradicts", "contradicts"): ("alternation", ["negation", "alternation"]),
    ("contradicts", "neutral"): ("alternation", ["negation", "alternation"]),
    ("neutral", "contradicts"): ("alternation", ["negation", "alternation"]),
}   # entails one way and contradicts the other: incoherent, left out

KIND_OF_SET = {
    ("equivalence", "forward"): "entail",
    ("negation", "alternation"): "contra",
    ("reverse", "cover", "independence"): "neutral",
    ("cover", "independence"): "neutral",
    ("equivalence", "forward", "reverse"): "mrpc",
}
KINDS = ("entail", "contra", "neutral", "mrpc")
MAX_TOKENS = 96


def kind_of(row: dict):
    return KIND_OF_SET.get(tuple(row["relation_set"]))


def pair(id_, a_raw, b_raw, source, split, human, relation_set, forced, weight) -> dict:
    a, b = repair(a_raw), repair(b_raw)
    question = any(t.rstrip("\"')").endswith("?") for t in (a, b))
    return {"id": id_, "a": a, "b": b, "source": source, "split": split, "human": human,
            "relation_set": relation_set, "forced": forced, "weight": weight,
            "flags": ["question"] if question else []}


def read_nli(corpus: str, split: str, file: str, tag: str):
    for n, row in enumerate(iter_jsonl(R / file)):
        gold = row.get("gold_label")
        if gold in NLI_SETS:
            source = f"{tag}:{row['genre']}" if row.get("genre") else tag
            yield pair(f"{corpus}/{split}/{n}", row["sentence1"], row["sentence2"], source,
                       split, gold, NLI_SETS[gold], NLI_FORCED[gold], 0.5)


def direction(value: str) -> str:
    v = value.lower()
    return "entails" if "entails" in v else "contradicts" if "contradicts" in v else "neutral"


def read_sick():
    with open(R / "SICK.txt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ab, ba = direction(row["entailment_AB"]), direction(row["entailment_BA"])
            if (ab, ba) not in SICK_LABELS:
                continue
            forced, members = SICK_LABELS[(ab, ba)]
            split = SICK_SPLIT[row["SemEval_set"].strip().upper()]
            yield pair(f"sick/{split}/{row['pair_ID']}", row["sentence_A"].strip(),
                       row["sentence_B"].strip(), "sick", split, f"{ab}/{ba}", members,
                       forced, 1.0)


def read_mrpc():
    # Quality 1 only (paraphrases); the file starts with a byte order mark
    with open(R / "msr_paraphrase_train.txt", newline="", encoding="utf-8-sig",
              errors="replace") as f:
        for n, row in enumerate(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)):
            if row.get("Quality", "").strip() == "1":
                yield pair(f"mrpc/train/{n}", row["#1 String"].strip(), row["#2 String"].strip(),
                           "mrpc", "train", "paraphrase", ["equivalence", "forward", "reverse"],
                           "equivalence", 1.0)


def collect() -> None:
    rows = [r for spec in NLI_FILES for r in read_nli(*spec)]
    rows += list(read_sick()) + list(read_mrpc())
    held = {pair_key(r["a"], r["b"]) for r in rows if r["source"] == "sick" and r["split"] != "train"}
    for r in rows:
        if r["split"] == "train" and pair_key(r["a"], r["b"]) in held:
            r["flags"].append("leaked")
    rows = [r for r in rows if r["a"] and r["b"]]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths.base_model())
    for i in range(0, len(rows), 4096):
        chunk = rows[i:i + 4096]
        ids = tok([r["a"] for r in chunk], [r["b"] for r in chunk])["input_ids"]
        for r, x in zip(chunk, ids):
            if len(x) > MAX_TOKENS:
                r["flags"].append("long96")
    write_jsonl(paths.PAIRS, rows)
    print(f"{paths.PAIRS}: {len(rows)} pairs")
    print("  " + ", ".join(f"{s}/{sp} {n}" for (s, sp), n in sorted(
        Counter((r["source"].split(":")[0], r["split"]) for r in rows).items())))


def pools(rows: list[dict]) -> dict[str, list[dict]]:
    """The annotation pools: every pair with a multi-member label set, once per text
    pair and set, test and dev pairs first. A pool row's id is the kind's initial
    and its position (e000123)."""
    order = {"test": 0, "dev": 1, "train": 2}
    seen, out = set(), {k: [] for k in KINDS}
    for r in sorted(rows, key=lambda r: order[r["split"]]):
        kind = kind_of(r)
        key = (r["a"], r["b"], tuple(r["relation_set"]))
        if kind is None or key in seen:
            continue
        seen.add(key)
        out[kind].append({"id": f"{kind[0]}{len(out[kind]):06d}", "a": r["a"], "b": r["b"],
                          "relation_set": r["relation_set"], "forced": r["forced"],
                          "source": r["source"], "split": r["split"]})
    return out


def merge() -> None:
    rows = read_jsonl(paths.PAIRS)
    label = {}
    for kind, pool in pools(rows).items():
        answers = {r["id"]: r["label"] for r in iter_jsonl(paths.ANNOTATION / f"{kind}.jsonl.gz")}
        for p in pool:
            label[(p["a"], p["b"], tuple(p["relation_set"]))] = answers[p["id"]]
    for r in rows:
        if kind_of(r) is not None:
            r["llm"] = label[(r["a"], r["b"], tuple(r["relation_set"]))]
    write_jsonl(paths.ANNOTATED, rows)
    answers = Counter(r["llm"] in r["relation_set"] if r["llm"] != "unsure" else "unsure"
                      for r in rows if "llm" in r)
    print(f"{paths.ANNOTATED}: {len(rows)} pairs, LLM answer inside the set {answers[True]}, "
          f"outside {answers[False]}, unsure {answers['unsure']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["collect", "merge"])
    {"collect": collect, "merge": merge}[ap.parse_args().step]()



if __name__ == "__main__":
    main()
