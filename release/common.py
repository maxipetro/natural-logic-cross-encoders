"""What the Hugging Face release contains: repository names, the runs behind each
model and the files behind each dataset. Shared by cards.py, export.py and upload.py."""
from __future__ import annotations

USER = "maxipetro"
GITHUB = "https://github.com/maxipetro/natural-logic-cross-encoders"
TITLE = "Cross Encoders for Natural Logic: Data and Models"
AUTHORS = "Petrowitsch, Maximilian and Bourget, David and Kapulkin, Chris"
YEAR = 2026
ARXIV = None              # the arXiv id ("2612.xxxxx") once the paper is announced

SEEDS = (13, 42, 7)
DEFAULT_SEED = 13         # the model's top level; every seed is also in seed<N>/

# model repository -> the run id of natural_logic.experiments without its seed
MODELS = {
    "deberta-v3-large-natural-logic": "dual-head/set0.3/drop",
    "deberta-v3-large-natural-logic-philosophy": "philosophy/dual-head",
}
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")

# dataset repository -> {path in the repository: path in this repository's data/}
DATASETS = {
    "natural-logic-corpus": {
        "data/train.jsonl": "builds/corpus/train.jsonl",
        "data/dev.jsonl": "builds/corpus/dev.jsonl",
        "data/test.jsonl": "builds/corpus/test.jsonl",
    },
    "natural-logic-philosophy": {
        "theses/train.jsonl": "builds/philosophy/train.jsonl",
        "theses/dev.jsonl": "builds/philosophy/dev.jsonl",
        "theses/test.jsonl": "builds/philosophy/test.jsonl",
        "terms/train.jsonl": "builds/terms/train.jsonl",
        "checked/theses.jsonl": "checked/theses.jsonl",
        "checked/terms.jsonl": "checked/terms.jsonl",
    },
}
# keys left out of the released rows: the bag-of-words baseline's prediction, which the
# philosophy build keeps on dev / test only (natural_logic.data.philosophy); the
# Hugging Face loader needs the same columns in every split of a config
DROP_KEYS = {"natural-logic-philosophy": ("bag_pred",)}


def model_id(name: str) -> str:
    return f"{USER}/{name}"


def citation() -> str:
    arxiv = (f"  eprint        = {{{ARXIV}}},\n  archivePrefix = {{arXiv}},\n"
             f"  primaryClass  = {{cs.CL}},\n  url           = {{https://arxiv.org/abs/{ARXIV}}}\n"
             if ARXIV else f"  note          = {{arXiv preprint}}\n")
    return (f"@misc{{petrowitsch{YEAR}crossencoders,\n"
            f"  title         = {{{TITLE}}},\n"
            f"  author        = {{{AUTHORS}}},\n"
            f"  year          = {{{YEAR}}},\n" + arxiv + "}")


def paper_link() -> str:
    return (f"[*{TITLE}*](https://arxiv.org/abs/{ARXIV})" if ARXIV else f"*{TITLE}*")
