"""Reading and writing JSONL files, plain or gzipped (`.gz`)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterable, Iterator


def _open(path: Path, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") \
        else open(path, mode, encoding="utf-8")


def iter_jsonl(path) -> Iterator[dict]:
    with _open(Path(path), "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path, rows: Iterable[dict]) -> int:
    """Write rows (non-ASCII characters as they are), creating the directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
