"""Mix builds into one: the training corpus, and the philosophy corpus with replay.

    python -m natural_logic.data.mix corpus               # natural + synthetic
    python -m natural_logic.data.mix philosophy-replay    # philosophy + terms + 8% of the corpus

    corpus              every split of the natural build and of the synthetic build
    philosophy-replay   the philosophy build (train and dev), the term theses (train), and
                        8% of the corpus's training pairs, drawn per relation, so that
                        finetuning on philosophy does not forget the general data

Every row gets the published schema (natural_logic.data.build.ROW_KEYS): a synthetic row is
labelled by its generator's rule, an LLM-generated philosophy row by the LLM.
"""
from __future__ import annotations

import argparse
import collections
import random

from .. import paths
from ..jsonl import read_jsonl, write_jsonl
from .build import ROW_KEYS

SEED = 7
# name -> (splits, parts); a part is (build, share of its training pairs, training only)
MIXES = {
    "corpus": (("train", "dev", "test"), [("natural", 1.0, False), ("synthetic", 1.0, False)]),
    "philosophy-replay": (("train", "dev"), [("philosophy", 1.0, False), ("terms", 1.0, True),
                                             ("corpus", 0.08, True)]),
}


def with_schema(r: dict) -> dict:
    if "label_source" not in r:
        origin = "rule" if r["source"].startswith("synth") else "llm"
        r = {**r, "relation_set": [r["relation"]], "forced": r["relation"],
             "label_source": origin, "human": None, "human_set": None,
             "llm": r["relation"] if origin == "llm" else None, "set_kind": None,
             "llm_verdict": None, "base_label_source": None, "swapped": False}
    return {k: r[k] for k in ROW_KEYS}


def stratified(rows: list[dict], share: float, rng: random.Random) -> list[dict]:
    if share >= 1.0:
        return rows
    by = collections.defaultdict(list)
    for r in rows:
        by[r["relation"]].append(r)
    out = []
    for _, group in sorted(by.items()):
        rng.shuffle(group)
        out += group[:max(1, round(len(group) * share))]
    return out


def mix(name: str) -> None:
    splits, parts = MIXES[name]
    rng = random.Random(SEED)
    for split in splits:
        rows = []
        for build, share, train_only in parts:
            if train_only and split != "train":
                continue
            got = read_jsonl(paths.build_file(build, split))
            rows += stratified(got, share, rng) if split == "train" else got
        rows = [with_schema(r) for r in rows]
        rng.shuffle(rows)
        write_jsonl(paths.build_file(name, split), rows)
        print(f"{name} {split}: {len(rows)} pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=sorted(MIXES))
    mix(ap.parse_args().name)


if __name__ == "__main__":
    main()
