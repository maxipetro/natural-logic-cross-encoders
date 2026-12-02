"""Where every input and output lives (relative to the repository root)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# downloaded (python -m natural_logic.data.download)
RAW = DATA / "raw"
PRETRAINED = ROOT / "pretrained"
BASE_MODEL = PRETRAINED / "deberta-v3-large"
REFERENCE_MODELS = {
    "nli-deberta-v3-large": PRETRAINED / "nli-deberta-v3-large",
    "laurer": PRETRAINED / "deberta-v3-large-mnli-fever-anli-ling-wanli",
}

# shipped in git
PROMPTS = ROOT / "prompts"
LEXICON = DATA / "wordnet_lexicon.json"
ANNOTATION = DATA / "llm" / "annotation"            # LLM labels of the natural pairs
PHILOSOPHY = DATA / "llm" / "philosophy"            # LLM-generated philosophy corpora
CHECKED = DATA / "checked"                          # the two hand-checked philosophy sets

# made by the pipeline (not in git)
NATURAL = DATA / "natural"
PAIRS = NATURAL / "pairs.jsonl"
ANNOTATED = NATURAL / "annotated.jsonl"
BUILDS = DATA / "builds"
TESTS = DATA / "tests"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"


def base_model() -> str:
    """The pretrained encoder: the local copy (natural_logic.data.download), else the
    Hugging Face hub."""
    return str(BASE_MODEL) if (BASE_MODEL / "config.json").exists() else "microsoft/deberta-v3-large"


def build_file(build: str, split: str) -> Path:
    return BUILDS / build / f"{split}.jsonl"


def run_dir(run_id: str) -> Path:
    return RUNS / run_id


def predictions(model: str, test: str) -> Path:
    """Predictions of a run (or a reference model) on a test set."""
    return RESULTS / "predictions" / model / f"{test}.jsonl.gz"
