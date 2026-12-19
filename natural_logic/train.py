"""Train one run of the experiment list, or a model on your own data.

    python -m natural_logic.train <run id>          # e.g. dual-head/set0.3/drop/s13
    python -m natural_logic.train --train T.jsonl --dev D.jsonl --out runs/mine [--arch ...]

Your own files have one pair per line: {"a": ..., "b": ..., "relation": ...}, and
optionally "relation_set" (the relations an annotation allows, trained with the set loss
plus --label-weight times the cross-entropy on "relation").

The run (natural_logic.experiments) fixes the architecture, the build, the label policy,
the treatment and the seed. Everything else is the same for every run:

    AdamW, learning rate 1e-5 for the encoder and three times that for the heads,
    weight decay 0.01, a linear schedule with 10% warm-up, batch size 64 (32 x 2
    accumulation steps), 3 epochs, gradient clipping at 1, bf16 autocast, pairs
    truncated to 96 tokens. Each epoch draws as many rows as the training split has,
    every relation equally likely, and swaps every pair to its converse with
    probability 1/2. The checkpoint is the epoch with the best seven-way macro-F1 on
    (at most 4,000 rows of) the development split, read like the training split; a
    prediction inside a row's label set counts as correct.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from . import experiments, paths
from .evaluate.metrics import macro_f1
from .classify import resolve
from .data.label_policy import Reading
from .model.architectures import ARCHITECTURES, build, load_weights
from .model.inputs import Collator, SwapDataset, balanced_sampler, load_examples, subsample
from .model.losses import total_loss

MAX_LENGTH = 96
BATCH_SIZE = 32
GRAD_ACCUM = 2
WEIGHT_DECAY = 0.01
WARMUP = 0.1
MAX_GRAD_NORM = 1.0
MAX_DEV = 4000
NUM_WORKERS = 2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parameter_groups(model, lr: float, head_lr: float) -> list[dict]:
    """The encoder at lr, the heads at head_lr; no weight decay on biases and norms."""
    encoder = {id(p) for p in model.encoder.parameters()}
    groups = []
    for is_encoder, rate in ((True, lr), (False, head_lr)):
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.requires_grad and (id(p) in encoder) == is_encoder:
                no = any(k in name for k in ("bias", "LayerNorm.weight", "layer_norm"))
                (no_decay if no else decay).append(p)
        groups += [{"params": decay, "weight_decay": WEIGHT_DECAY, "lr": rate},
                   {"params": no_decay, "weight_decay": 0.0, "lr": rate}]
    return groups


@torch.no_grad()
def dev_score(model, loader, device) -> float:
    """Seven-way macro-F1, a prediction inside the label set counting as correct."""
    model.eval()
    preds, golds = [], []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(**inputs).relation_logits.float().argmax(-1).cpu()
        in_set = batch["allowed"].gather(1, pred[:, None]).squeeze(1) > 0
        preds.append(pred)
        golds.append(torch.where(in_set, pred, batch["label"]))
    model.train()
    return macro_f1(torch.cat(preds).numpy(), torch.cat(golds).numpy())


def fit(train_file, dev_file, out_dir, arch: str, *, rd: Optional[Reading] = None,
        hard_labels: bool = False, label_weight: float = 0.3, seed: int = 13, epochs: int = 3,
        lr: float = 1e-5, head_lr_factor: float = 3.0, init_from=None) -> None:
    """Train `arch` on a train and a dev file and save the best epoch in out_dir
    (model.pt, config.json, the tokenizer). `rd` is the label reading of corpus rows
    (natural_logic.data.label_policy); rows without the LLM fields are read as written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ex = load_examples(train_file, rd, hard_labels=hard_labels)
    dev_ex = subsample(load_examples(dev_file, rd, hard_labels=hard_labels), MAX_DEV, seed=seed)
    print(f"{out_dir}: {len(train_ex)} train rows, {len(dev_ex)} dev rows", flush=True)

    base = paths.base_model()
    tokenizer = AutoTokenizer.from_pretrained(base)
    collate = Collator(tokenizer, MAX_LENGTH, separate=arch == "bi-encoder")
    train_loader = DataLoader(SwapDataset(train_ex), batch_size=BATCH_SIZE,
                              sampler=balanced_sampler(train_ex), collate_fn=collate,
                              num_workers=NUM_WORKERS, drop_last=True)
    dev_loader = DataLoader(dev_ex, batch_size=2 * BATCH_SIZE, collate_fn=collate,
                            num_workers=NUM_WORKERS)

    model = build(arch, base)
    if init_from:
        model.load_state_dict(load_weights(init_from))
    model.to(device).train()
    optimizer = torch.optim.AdamW(parameter_groups(model, lr, lr * head_lr_factor), lr=lr)
    steps = len(train_loader) // GRAD_ACCUM * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP), steps)

    best = -1.0
    for epoch in range(epochs):
        started, running = time.time(), 0.0
        for i, batch in enumerate(train_loader):
            inputs = {k: v.to(device) for k, v in batch["inputs"].items()}
            targets = {k: v.to(device) for k, v in batch.items() if k != "inputs"}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(**inputs)
            loss = total_loss(arch, out, targets, label_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}, batch {i}")
            (loss / GRAD_ACCUM).backward()
            running += float(loss)
            if (i + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if (i + 1) % (50 * GRAD_ACCUM) == 0:
                    print(f"epoch {epoch} batch {i + 1}/{len(train_loader)} "
                          f"loss {running / (i + 1):.4f}", flush=True)
        score = dev_score(model, dev_loader, device)
        print(f"epoch {epoch}: dev macro-F1 {score:.4f} ({(time.time() - started) / 60:.0f} min)",
              flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / "model.pt")
            tokenizer.save_pretrained(out_dir)
            (out_dir / "config.json").write_text(json.dumps(
                {"arch": arch, "epoch": epoch, "dev_macro_f1": score, "max_length": MAX_LENGTH,
                 "encoder": model.encoder.config.to_dict()}, indent=2) + "\n")
    print(f"{out_dir}: best dev macro-F1 {best:.4f}")


def train(run: experiments.Run) -> None:
    """One run of the experiment list."""
    fit(paths.build_file(run.build, "train"), paths.build_file(run.build, "dev"),
        paths.run_dir(run.id), run.arch, rd=run.reading(), hard_labels=run.hard_labels(),
        label_weight=run.label_weight, seed=run.seed, epochs=run.epochs, lr=run.lr,
        head_lr_factor=run.head_lr_factor,
        init_from=paths.run_dir(run.init_from) if run.init_from else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="a run id of natural_logic.experiments")
    ap.add_argument("--train", help="your own training file (JSONL: a, b, relation, "
                                    "optionally relation_set)")
    ap.add_argument("--dev", help="your own dev file, same format")
    ap.add_argument("--out", help="the run directory to write")
    ap.add_argument("--arch", default="dual-head", choices=sorted(ARCHITECTURES))
    ap.add_argument("--label-weight", type=float, default=0.3,
                    help="lambda of the set loss (rows with a relation_set)")
    ap.add_argument("--hard-labels", action="store_true",
                    help="ignore relation_set and train on the label alone")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--init-from", help="a trained run directory or hub model to start from "
                                        "(same --arch), e.g. maxipetro/deberta-v3-large-natural-logic")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    if args.run:
        train(experiments.run(args.run))
    elif args.train and args.dev and args.out:
        fit(args.train, args.dev, args.out, args.arch, hard_labels=args.hard_labels,
            label_weight=args.label_weight, seed=args.seed, epochs=args.epochs, lr=args.lr,
            init_from=resolve(args.init_from) if args.init_from else None)
    else:
        ap.error("give a run id, or --train, --dev and --out")


if __name__ == "__main__":
    main()
