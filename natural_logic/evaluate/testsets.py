"""Every test set of the paper, prepared once as data/tests/<name>.jsonl.

    python -m natural_logic.evaluate.testsets

    own-test          the corpus's test split (both orders), with every label field: the
                      readings `agree` and `all` give the three-way comparison with the
                      reference models, `union` the calibration; its SICK pairs whose label
                      is fixed (a definite human label, or the LLM's answer inside the human
                      set) are SICK-7
    mnli-mm, anli,    three-way test sets: MNLI dev-mismatched, ANLI test (rounds 1 to 3),
    wanli, lingnli    WANLI test, LingNLI dev (gold3: 0 entailment, 1 contradiction, 2 neutral)
    fracas-single     FraCaS, single-premise problems (MacCartney and Manning 2008)
    fracas-all        FraCaS, every problem with its premises joined
    med               MED: entailment -> {equivalence, forward}, neutral -> the rest
    sicck             SICCK, labelled with the seven relations (some rows with two)
    philosophy-test   the philosophy corpus's test split (the hard subset: llm-phil-hard)
    checked-theses    140 NLI-style philosophy test pairs, checked by hand
    checked-terms     140 term theses, written and checked by hand

A row has `a`, `b` and either `allowed` (the relations the annotation allows), `gold3`
or `relation`.
"""
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET

from .. import paths
from ..jsonl import iter_jsonl, read_jsonl, write_jsonl
from ..relations import RELATIONS

GOLD3 = {"entailment": 0, "contradiction": 1, "neutral": 2}
THREE_WAY_FILES = {"mnli-mm": "multinli_1.0_dev_mismatched.jsonl", "anli": "anli/test.jsonl",
                   "wanli": "wanli/test.jsonl", "lingnli": "lingnli/dev.jsonl"}
ENTAILS, EXCLUSIVE, NEITHER = ["equivalence", "forward"], ["negation", "alternation"], \
    ["reverse", "cover", "independence"]
FRACAS_ANSWERS = {"yes": ENTAILS, "no": EXCLUSIVE, "unknown": NEITHER}
SICCK_LABELS = {"fe": "forward", "re": "reverse", "negation": "negation",
                "alternation": "alternation", "neutral": "independence"}


def three_way(file: str) -> list[dict]:
    out = []
    for r in iter_jsonl(paths.RAW / file):
        a, b = r["sentence1"].strip(), r["sentence2"].strip()
        if r.get("gold_label") in GOLD3 and a and b:
            out.append({"a": a, "b": b, "gold3": GOLD3[r["gold_label"]],
                        "genre": r.get("genre", "")})
    return out


def fracas(single_premise: bool) -> list[dict]:
    """Problems with a yes / no / unknown answer (the 12 `undef` are left out); the
    premises against the declarative hypothesis. Sections come from the
    <comment class="section"> markers between the problems."""
    out, section = [], ""
    for el in ET.parse(paths.RAW / "benchmarks" / "fracas.xml").getroot().iter():
        if el.tag == "comment" and el.get("class") == "section" and (el.text or "").strip():
            section = el.text.strip().split()[0]
        if el.tag != "problem":
            continue
        answer = (el.get("fracas_answer") or "").strip().lower().split(",")[0].strip()
        premises = [" ".join(c.text.split()) for c in el if c.tag == "p" and (c.text or "").strip()]
        hyps = [" ".join(c.text.split()) for c in el if c.tag == "h" and (c.text or "").strip()]
        if answer in FRACAS_ANSWERS and premises and hyps \
                and not (single_premise and len(premises) > 1):
            out.append({"a": " ".join(premises), "b": hyps[0], "allowed": FRACAS_ANSWERS[answer],
                        "section": section.split(".")[0], "id": el.get("id")})
    return out


def med() -> list[dict]:
    out = []
    with open(paths.RAW / "benchmarks" / "MED.tsv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            label = r["gold_label"].strip().lower()
            allowed = ENTAILS if label.startswith("entail") else \
                [x for x in RELATIONS if x not in ENTAILS]
            out.append({"a": r["sentence1"].strip(), "b": r["sentence2"].strip(),
                        "allowed": allowed, "genre": r.get("genre", "")})
    return out


def sicck() -> list[dict]:
    out = []
    with open(paths.RAW / "benchmarks" / "SICCK-Ground-Truth-apr24.csv", newline="",
              encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    label_col = next(k for k in rows[0] if k.lower().startswith("ground truth"))
    for r in rows:
        parts = [re.sub(r"[^a-z]", "", p.lower()) for p in re.split(r"\s*\|\s*", r[label_col].strip())]
        allowed = [SICCK_LABELS[p] for p in parts if p in SICCK_LABELS]
        if allowed and r["Premise"].strip() and r["Hypothesis"].strip():
            out.append({"a": r["Premise"].strip(), "b": r["Hypothesis"].strip(),
                        "allowed": allowed})
    return out


def build() -> dict[str, list[dict]]:
    sets = {"own-test": read_jsonl(paths.build_file("corpus", "test"))}
    sets.update({name: three_way(file) for name, file in THREE_WAY_FILES.items()})
    sets["fracas-single"] = fracas(single_premise=True)
    sets["fracas-all"] = fracas(single_premise=False)
    sets["med"] = med()
    sets["sicck"] = sicck()
    sets["philosophy-test"] = read_jsonl(paths.build_file("philosophy", "test"))
    sets["checked-theses"] = read_jsonl(paths.CHECKED / "theses.jsonl")
    sets["checked-terms"] = read_jsonl(paths.CHECKED / "terms.jsonl")
    return sets


def load(name: str) -> list[dict]:
    return read_jsonl(paths.TESTS / f"{name}.jsonl")


def main():
    for name, rows in build().items():
        write_jsonl(paths.TESTS / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} pairs")


if __name__ == "__main__":
    main()
