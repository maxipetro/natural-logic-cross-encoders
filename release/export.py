"""Put the Hugging Face release together, one folder per repository (run where the
runs are, i.e. on the cluster that trained them; CPU, about 2 GB of memory).

    python release/export.py OUT [--repo DIR]

DIR is the repository with runs/, data/builds/, data/checked/ and
pretrained/deberta-v3-large (default: the one this script is in). OUT gets

    models/<name>/              seed 13 at the top level, every seed in seed<N>/:
                                model.safetensors (model.pt converted and checked tensor
                                by tensor), config.json (+ run id, seed, encoder config),
                                the tokenizer, README.md
    datasets/<name>/            the build files (release/common.py), README.md

The cards are copied from release/cards/ (python release/cards.py). Upload with
release/upload.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def encoder_config(repo: Path) -> dict:
    cfg = json.loads((repo / "pretrained" / "deberta-v3-large" / "config.json").read_text())
    for k in ("transformers_version", "torch_dtype", "dtype", "_name_or_path"):
        cfg.pop(k, None)
    return cfg


def export_run(src: Path, dst: Path, run_id: str, seed: int, encoder: dict) -> None:
    if (dst / "model.safetensors").exists() and (dst / "config.json").exists():
        print("exists:", dst, flush=True)
        return
    dst.mkdir(parents=True, exist_ok=True)
    state = torch.load(src / "model.pt", map_location="cpu")
    tensors = {k: v.detach().clone().contiguous() for k, v in state.items()}
    save_file(tensors, dst / "model.safetensors.tmp", metadata={"format": "pt"})
    back = load_file(dst / "model.safetensors.tmp")
    assert back.keys() == state.keys(), f"{src}: keys differ"
    for k, v in state.items():
        assert back[k].dtype == v.dtype and torch.equal(back[k], v), f"{src}: {k} differs"
    os.replace(dst / "model.safetensors.tmp", dst / "model.safetensors")
    config = json.loads((src / "config.json").read_text())
    config.update({"run_id": f"{run_id}/s{seed}", "seed": seed, "encoder": encoder})
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / f, dst / f)
    print(f"{dst}: {len(state)} tensors, {sum(v.numel() for v in state.values()):,} parameters",
          flush=True)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def export_models(repo: Path, out: Path) -> None:
    encoder = encoder_config(repo)
    for name, run_id in C.MODELS.items():
        base = out / "models" / name
        for seed in C.SEEDS:
            src = repo / "runs" / run_id / f"s{seed}"
            if not (src / "TRAINED").exists():
                raise SystemExit(f"{src}: not trained")
            export_run(src, base / f"seed{seed}", run_id, seed, encoder)
        for f in C.MODEL_FILES:
            link_or_copy(base / f"seed{C.DEFAULT_SEED}" / f, base / f)
        shutil.copyfile(HERE / "cards" / f"{name}.md", base / "README.md")


def export_datasets(repo: Path, out: Path) -> None:
    for name, files in C.DATASETS.items():
        base = out / "datasets" / name
        drop = C.DROP_KEYS.get(name, ())
        for dst, src in files.items():
            src, dst = repo / "data" / src, base / dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            n = 0
            with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
                for line in f:
                    row = json.loads(line)
                    for k in drop:
                        row.pop(k, None)
                    g.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
            print(f"{dst}: {n:,} rows", flush=True)
        shutil.copyfile(HERE / "cards" / f"{name}.md", base / "README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--repo", type=Path, default=HERE.parent)
    ap.add_argument("--only", choices=("models", "datasets"))
    args = ap.parse_args()
    if args.only != "datasets":
        export_models(args.repo, args.out)
    if args.only != "models":
        export_datasets(args.repo, args.out)


if __name__ == "__main__":
    main()
