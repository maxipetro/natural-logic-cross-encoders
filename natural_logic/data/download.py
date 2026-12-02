"""Download the raw corpora, the benchmarks and the pretrained checkpoints.

    python -m natural_logic.data.download

Needs internet (on a cluster: the login node). Every file is checked against the
MD5 of the copy the experiments used, so a changed upstream release is noticed
before anything is built from it. Files already present are skipped.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from .. import paths
from ..jsonl import write_jsonl

# local file -> (url, member of the archive or None, md5)
FILES = {
    "SICK.txt": ("https://zenodo.org/records/2787612/files/SICK.zip", "SICK.txt",
                 "56df791249be8c7a6afe8fdc8fcb43ad"),
    "multinli_1.0_train.jsonl": ("https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip",
                                 "multinli_1.0/multinli_1.0_train.jsonl",
                                 "d665d09974a52cec239502f801373e31"),
    "multinli_1.0_dev_matched.jsonl": ("https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip",
                                       "multinli_1.0/multinli_1.0_dev_matched.jsonl",
                                       "737f792e63773ef211ac9bbb4f6d8212"),
    "multinli_1.0_dev_mismatched.jsonl": ("https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip",
                                          "multinli_1.0/multinli_1.0_dev_mismatched.jsonl",
                                          "2b8c9378aa8e8885913f9bfb012c1435"),
    # SNLI: only the premises, as caption sentences for the word-swap generators
    "snli_1.0_train.jsonl": ("https://nlp.stanford.edu/projects/snli/snli_1.0.zip",
                             "snli_1.0/snli_1.0_train.jsonl", "ff0cea1eb2dd6d4cec2d5698f6f66ee5"),
    "snli_1.0_dev.jsonl": ("https://nlp.stanford.edu/projects/snli/snli_1.0.zip",
                           "snli_1.0/snli_1.0_dev.jsonl", "b23798a0751d9a3dccac16a232496ca5"),
    "paws_wiki/train.tsv": ("https://storage.googleapis.com/paws/english/paws_wiki_labeled_final.tar.gz",
                            "final/train.tsv", "d034c5133439b1378c090d8997214064"),
    "paws_wiki/dev.tsv": ("https://storage.googleapis.com/paws/english/paws_wiki_labeled_final.tar.gz",
                          "final/dev.tsv", "2bcba78442e252d4b6af8992a0b2866a"),
    "msr_paraphrase_train.txt": ("https://dl.fbaipublicfiles.com/senteval/senteval_data/msr_paraphrase_train.txt",
                                 None, "793daf7b6224281e75fe61c1f80afe35"),
    "benchmarks/MED.tsv": ("https://raw.githubusercontent.com/verypluming/MED/master/MED.tsv",
                           None, "5d7ba9d1ad49a9a45363a3c271a4dff8"),
    "benchmarks/SICCK-Ground-Truth-apr24.csv": (
        "https://raw.githubusercontent.com/sushmaakoju/natural-logic/main/data/SICCK-Ground-Truth-apr24.csv",
        None, "6647f4d1be4c15a56003a7ac2b240618"),
    "benchmarks/fracas.xml": ("https://nlp.stanford.edu/~wcmac/downloads/fracas.xml", None,
                              "11c7653d494ff203eee09c47802a5951"),
}

# NLI corpora from the Hugging Face hub, converted to MNLI's JSONL format
# (sentence1, sentence2, gold_label, genre, pairID). local file -> md5
HUB_FILES = {
    "wanli/train.jsonl": "f1d9756245d80d3e9c5f57a93c82cef5",
    "wanli/test.jsonl": "5b39aa660d9b4d511bf8faab459a0e86",
    "anli/train.jsonl": "fd8c8612f34bb43c9012273a41572290",
    "anli/test.jsonl": "8a2c8e086a095e06f53df1899bb3458c",
    "lingnli/train.jsonl": "83b7c783236b4cef3a2c6f8ef5cca147",
    "lingnli/dev.jsonl": "bf14fc6dec1a84647f900c51b968a520",
}

CHECKPOINTS = {
    paths.BASE_MODEL: "microsoft/deberta-v3-large",
    paths.REFERENCE_MODELS["nli-deberta-v3-large"]: "cross-encoder/nli-deberta-v3-large",
    paths.REFERENCE_MODELS["laurer"]: "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
}

HF_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path: Path, expected: str) -> None:
    got = md5(path)
    print(f"  {'ok' if got == expected else 'MD5 DIFFERS'}  {path} ({got})")


_fetched: dict[str, bytes] = {}


def fetch(url: str) -> bytes:
    if url not in _fetched:
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r:
            _fetched[url] = r.read()
    return _fetched[url]


def extract(blob: bytes, url: str, member: str) -> bytes:
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            return z.read(member)
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        return t.extractfile(member).read()


def nli_rows(records, *, premise, hypothesis, label, genre, pair_id):
    for i, rec in enumerate(records):
        value = rec.get(label)
        gold = HF_LABELS.get(int(value)) if str(value).strip().isdigit() else \
            (value.strip().lower() if isinstance(value, str) else None)
        a, b = (rec.get(premise) or "").strip(), (rec.get(hypothesis) or "").strip()
        if gold in HF_LABELS.values() and a and b:
            yield {"sentence1": a, "sentence2": b, "gold_label": gold,
                   "genre": genre(rec) if callable(genre) else genre,
                   "pairID": str(rec.get(pair_id, i))}


def hub_corpora() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def jsonl(repo, name):
        with open(hf_hub_download(repo, name, repo_type="dataset"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def parquet(repo, name):
        return pq.read_table(hf_hub_download(repo, name, repo_type="dataset")).to_pylist()

    made = {}
    for split in ("train", "test"):
        made[f"wanli/{split}.jsonl"] = list(nli_rows(
            jsonl("alisawuffles/WANLI", f"{split}.jsonl"), premise="premise",
            hypothesis="hypothesis", label="gold", genre="wanli", pair_id="pairID"))
        made[f"anli/{split}.jsonl"] = [row for rnd in ("r1", "r2", "r3") for row in nli_rows(
            parquet("facebook/anli", f"plain_text/{split}_{rnd}-00000-of-00001.parquet"),
            premise="premise", hypothesis="hypothesis", label="label", genre=rnd,
            pair_id="uid")]
    for split, prefix in (("train", "train_{}_combined"), ("dev", "val_{}_combined")):
        rows = []
        for protocol, part in (("baseline", "baseline" if split == "train" else "base"),
                               ("LotS", "LotS"), ("LitL", "LitL")):
            recs = parquet("tasksource/lingnli", prefix.format(part) + ".parquet")
            cols = set(recs[0])
            rows += nli_rows(recs, premise="premise" if "premise" in cols else "sentence1",
                             hypothesis="hypothesis" if "hypothesis" in cols else "sentence2",
                             label=next(c for c in ("label", "gold_label", "gold") if c in cols),
                             genre=protocol, pair_id="pairID")
        made[f"lingnli/{split}.jsonl"] = rows
    for name, rows in made.items():
        write_jsonl(paths.RAW / name, rows)


def main():
    for name, (url, member, expected) in FILES.items():
        path = paths.RAW / name
        if not path.exists():
            blob = fetch(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(extract(blob, url, member) if member else blob)
        check(path, expected)
    if not all((paths.RAW / name).exists() for name in HUB_FILES):
        hub_corpora()
    for name, expected in HUB_FILES.items():
        check(paths.RAW / name, expected)
    from huggingface_hub import snapshot_download
    for local, repo in CHECKPOINTS.items():
        if not (local / "config.json").exists():
            snapshot_download(repo, local_dir=local)
        print(f"  ok  {local}")


if __name__ == "__main__":
    main()
