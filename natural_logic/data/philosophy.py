"""The philosophy corpus: data/builds/philosophy/ (NLI-style theses) and data/builds/terms/.

    python -m natural_logic.data.philosophy

Two LLM-generated parts (natural_logic.llm.philosophy made them; shipped in
data/llm/philosophy/):

    theses   pairs of philosophical theses for every PhilPapers subarea, in the style of
             NLI data (source llm-phil:<topic>)
    terms    short theses whose relation turns on what technical terms mean, written for
             subareas of the theses' training split only (source llm-phil-terms:<topic>);
             training data only

The theses are split by topic group, the first three levels of the PhilPapers
category (453 groups), so that no area appears in two splits: groups are drawn per
area until test and dev hold about 10% and 5% of its pairs. Training pairs that share
a sentence with a dev or test pair are dropped. A pair generated in both orders whose
labels are not each other's converse is dropped from every split.

The hard subset: dev and test pairs that a bag-of-words model gets wrong are tagged
llm-phil-hard. The model sees A and B as two separate bags of unigrams and bigrams, so
it cannot compare them; it is fitted on the training split.
"""
from __future__ import annotations

import collections
import random
import re
import unicodedata
import zlib

import torch

from .. import paths
from ..jsonl import read_jsonl, write_jsonl
from ..relations import RELATIONS, converse_name

SEED = 13
GROUP_DEPTH = 3
TEST_FRAC, DEV_FRAC = 0.10, 0.05


def norm(s: str) -> str:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()
    return s.rstrip(".")


def group_of(topic: str, depth: int = GROUP_DEPTH) -> str:
    parts = [p.strip(" >") for p in topic.split(" > ") if p.strip(" >")]
    return " > ".join(parts[:depth])


def without_order_conflicts(rows: list[dict]) -> list[dict]:
    label = {(norm(r["a"]), norm(r["b"])): r["relation"] for r in rows}
    conflicting = {k for k, rel in label.items()
                   if k[::-1] in label and label[k[::-1]] != converse_name(rel)}
    return [r for r in rows if (norm(r["a"]), norm(r["b"])) not in conflicting]


def assign_groups(rows: list[dict]) -> dict[str, str]:
    """Topic group -> split. A group goes to test (then dev) while its area is below
    the target share, unless it would overshoot it by more than half its size."""
    size = collections.Counter(group_of(r["topic"]) for r in rows)
    area_rows = collections.Counter(group_of(r["topic"], 1) for r in rows)
    groups = sorted(size)
    random.Random(SEED).shuffle(groups)
    got, split = collections.Counter(), {}
    for g in groups:
        area = g.split(" > ")[0]
        split[g] = "train"
        for name, frac in (("test", TEST_FRAC), ("dev", DEV_FRAC)):
            if got[area, name] + size[g] / 2 <= frac * area_rows[area]:
                split[g] = name
                break
        got[area, split[g]] += size[g]
    return split


def bag_features(rows, buckets=1 << 20):
    """Unigrams and bigrams of A and of B as separate, hashed, L2-normalised bags."""
    ij, vals = [[], []], []
    for i, r in enumerate(rows):
        feats = set()
        for side in ("a", "b"):
            w = re.findall(r"[a-z']+", r[side].lower())
            for t in w + [x + "_" + y for x, y in zip(w, w[1:])]:
                feats.add(zlib.crc32(f"{side}:{t}".encode()) % buckets)
        for j in sorted(feats):
            ij[0].append(i)
            ij[1].append(j)
            vals.append(len(feats) ** -0.5)
    return torch.sparse_coo_tensor(torch.tensor(ij), torch.tensor(vals),
                                   (len(rows), buckets)).coalesce().to_sparse_csr()


def bag_predictions(train: list[dict], others: list[list[dict]]) -> list[list[str]]:
    """Fit the bag model (logistic regression, 150 Adam steps) on train, predict others."""
    torch.manual_seed(0)
    x = bag_features(train)
    y = torch.tensor([RELATIONS.index(r["relation"]) for r in train])
    w = torch.zeros(x.shape[1], len(RELATIONS), requires_grad=True)
    b = torch.zeros(len(RELATIONS), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w + b, y) + 1e-5 * (w * w).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return [[RELATIONS[k] for k in (bag_features(o) @ w + b).argmax(1).tolist()]
                for o in others]


def theses() -> None:
    rows = without_order_conflicts(read_jsonl(paths.PHILOSOPHY / "theses.jsonl.gz"))
    split = assign_groups(rows)
    held = {norm(r[k]) for r in rows if split[group_of(r["topic"])] != "train" for k in ("a", "b")}
    out = {s: [] for s in ("train", "dev", "test")}
    for r in rows:
        g = group_of(r["topic"])
        if split[g] == "train" and (norm(r["a"]) in held or norm(r["b"]) in held):
            continue
        out[split[g]].append({**r, "source": "llm-phil:" + r["source"].removeprefix("llm-phil/"),
                              "group": g})
    for s, preds in zip(("dev", "test"), bag_predictions(out["train"], [out["dev"], out["test"]])):
        for row, pred in zip(out[s], preds):
            row["bag_pred"] = pred
            if pred != row["relation"]:
                row["source"] = row["source"].replace("llm-phil:", "llm-phil-hard:", 1)
    rng = random.Random(SEED)
    for s, split_rows in out.items():
        rng.shuffle(split_rows)
        write_jsonl(paths.build_file("philosophy", s), split_rows)
        print(f"philosophy {s}: {len(split_rows)} pairs")


def terms() -> None:
    rows = without_order_conflicts(read_jsonl(paths.PHILOSOPHY / "terms.jsonl.gz"))
    rows = [{**r, "source": "llm-phil-terms:" + r["source"].removeprefix("llm-phil/"),
             "group": group_of(r["topic"])} for r in rows]
    random.Random(SEED).shuffle(rows)
    write_jsonl(paths.build_file("terms", "train"), rows)
    print(f"terms train: {len(rows)} pairs")


def main():
    theses()
    terms()


if __name__ == "__main__":
    main()
