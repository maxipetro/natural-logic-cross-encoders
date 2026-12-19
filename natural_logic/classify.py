"""Classify sentence pairs with a trained model.

    python -m natural_logic.classify runs/mine pairs.jsonl > predictions.jsonl
    python -m natural_logic.classify maxipetro/deberta-v3-large-natural-logic pairs.jsonl

    from natural_logic.classify import Classifier
    clf = Classifier("maxipetro/deberta-v3-large-natural-logic")   # or a run directory
    clf(["A man is sitting."], ["A man is not sitting."])
    # [{"relation": "negation", "probabilities": {"equivalence": 0.01, ...}}]

The input file has one pair per line, {"a": ..., "b": ...}; each output line is the
input row with "relation" (the most probable relation) and "probabilities" added. By
default the distribution averages both orders, p(r | A, B) and p(converse r | B, A),
so that (A, B) and (B, A) always get converse relations.

A model is a run directory or a model on the Hugging Face hub. A released model holds
seed 13 at its top level and every seed in a folder: "maxipetro/<model>/seed42" is
seed 42.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import paths
from .jsonl import iter_jsonl
from .model.architectures import load
from .model.inputs import Collator, Example
from .relations import CONVERSE, RELATIONS


MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def resolve(model) -> Path:
    """A local run directory as it is; a hub model ("user/name" or
    "user/name/<folder>") downloaded into the Hugging Face cache."""
    if Path(model).is_dir():
        return Path(model)
    parts = str(model).strip("/").split("/")
    if len(parts) < 2:
        raise FileNotFoundError(f"{model}: neither a directory nor a hub model (user/name)")
    from huggingface_hub import hf_hub_download
    repo, folder = "/".join(parts[:2]), "/".join(parts[2:]) or None
    files = [hf_hub_download(repo, f, subfolder=folder) for f in MODEL_FILES]
    return Path(files[0]).parent


class Classifier:
    def __init__(self, model, *, both_orders: bool = True, batch_size: int = 64):
        run_dir = resolve(model)
        self.model, config = load(run_dir, paths.base_model())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.collate = Collator(AutoTokenizer.from_pretrained(run_dir), config["max_length"],
                                separate=config["arch"] == "bi-encoder")
        self.both_orders, self.batch_size = both_orders, batch_size

    @torch.no_grad()
    def probabilities(self, a: list[str], b: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(a), self.batch_size):
            batch = self.collate([Example(x, y, 0, (0,)) for x, y in
                                  zip(a[i:i + self.batch_size], b[i:i + self.batch_size])])
            inputs = {k: v.to(self.device) for k, v in batch["inputs"].items()}
            out.append(torch.softmax(self.model(**inputs).relation_logits.float(), -1).cpu())
        return torch.cat(out)

    def __call__(self, a: list[str], b: list[str]) -> list[dict]:
        p = self.probabilities(a, b)
        if self.both_orders:
            p = (p + self.probabilities(b, a)[:, list(CONVERSE)]) / 2
        return [{"relation": RELATIONS[int(row.argmax())],
                 "probabilities": {r: round(float(x), 4) for r, x in zip(RELATIONS, row)}}
                for row in p]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="run directory or hub model (user/name[/seed42])")
    ap.add_argument("pairs", help="JSONL with a and b")
    ap.add_argument("--one-order", action="store_true", help="do not average both orders")
    args = ap.parse_args()
    clf = Classifier(args.model, both_orders=not args.one_order)
    rows = list(iter_jsonl(args.pairs))
    for row, got in zip(rows, clf([r["a"] for r in rows], [r["b"] for r in rows])):
        sys.stdout.write(json.dumps({**row, **got}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
