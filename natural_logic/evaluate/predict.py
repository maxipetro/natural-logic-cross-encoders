"""Predict one run (or a reference model) on every test set, in both orders.

    python -m natural_logic.evaluate.predict <run id>        # one of our runs (GPU)
    python -m natural_logic.evaluate.predict --references    # the two three-way reference models

For every pair of every test set it saves the model's distribution for (A, B) as `p`
and for (B, A) as `q` (seven relations for our models; entailment, contradiction,
neutral for the reference models) in results/predictions/<model>/<test>.jsonl.gz.
Every metric is computed from these files (natural_logic.report).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .. import experiments, paths
from ..jsonl import write_jsonl
from ..model.architectures import load
from ..model.inputs import Collator, Example
from .testsets import load as load_test

TESTS = ("own-test", "mnli-mm", "anli", "wanli", "lingnli", "fracas-single", "fracas-all",
         "med", "sicck", "philosophy-test", "checked-theses", "checked-terms")
MAX_LENGTH = 96
BATCH_SIZE = 64


@torch.no_grad()
def probabilities(forward, collate, pairs: list[tuple[str, str]], device) -> np.ndarray:
    out = []
    for i in range(0, len(pairs), BATCH_SIZE):
        batch = collate([Example(a, b, 0, (0,)) for a, b in pairs[i:i + BATCH_SIZE]])
        inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = forward(inputs)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def save(name: str, forward, collate, device) -> None:
    for test in TESTS:
        rows = load_test(test)
        pairs = [(r["a"], r["b"]) for r in rows]
        p = probabilities(forward, collate, pairs, device)
        q = probabilities(forward, collate, [(b, a) for a, b in pairs], device)
        write_jsonl(paths.predictions(name, test),
                    ({"p": [round(float(x), 5) for x in pi], "q": [round(float(x), 5) for x in qi]}
                     for pi, qi in zip(p, q)))
        print(f"{name} {test}: {len(rows)} pairs", flush=True)


def three_way_order(config) -> list[int]:
    """The checkpoint's label indices of entailment, contradiction and neutral."""
    order = {}
    for i, label in config.id2label.items():
        for name in ("entail", "contradict", "neutral"):
            if name in label.lower():
                order[name] = int(i)
    return [order["entail"], order["contradict"], order["neutral"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="a run id of natural_logic.experiments")
    ap.add_argument("--references", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.references:
        for name, path in paths.REFERENCE_MODELS.items():
            tokenizer = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
            order = three_way_order(model.config)
            save(name, lambda x: model(**x).logits[:, order], Collator(tokenizer, MAX_LENGTH), device)
        return
    run = experiments.run(args.run)
    model, _ = load(paths.run_dir(run.id), paths.base_model())
    model.to(device).eval()
    collate = Collator(AutoTokenizer.from_pretrained(paths.base_model()), MAX_LENGTH,
                       separate=run.arch == "bi-encoder")
    save(run.id, lambda x: model(**x).relation_logits, collate, device)


if __name__ == "__main__":
    main()
