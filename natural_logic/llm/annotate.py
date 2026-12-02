"""The LLM annotation of the natural pairs: which relation of the human label set holds.

    python -m natural_logic.llm.annotate <kind>                        # entail, contra, neutral, mrpc
    python -m natural_logic.llm.annotate <kind> --dump-requests FILE   # no API calls

gpt-6-luna (OpenAI, reasoning effort medium, flex tier) reads the instructions in
prompts/natlog_annotation_v3.md and gets 20 pairs per call, each with its candidate
relations (the human label set). It answers with one relation per pair, a relation
outside the set if none of the candidates fits, or `unsure`. The answers are appended
to data/llm/annotation/<kind>.jsonl.gz as (pool id, label); a rerun continues where a
run stopped. The pools are made by natural_logic.data.natural.pools from data/natural/pairs.jsonl.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import threading

from .. import paths
from ..data.natural import KINDS, pools
from ..jsonl import iter_jsonl, read_jsonl
from ..relations import RELATIONS
from .client import Client, dump_requests, prompt, run_calls

ANSWERS = list(RELATIONS) + ["unsure"]
PAIRS_PER_CALL = 20
OUTPUT_FORMAT = """# Output format

Return only a JSON object of this form, with one item per pair in the given order, and nothing else:

{"items": [{"id": <id>, "label": "<one of: equivalence, forward, reverse, negation, alternation, cover, independence, unsure>"}, ...]}"""
SCHEMA = {"type": "object",
          "properties": {"items": {"type": "array", "items": {
              "type": "object",
              "properties": {"id": {"type": "integer"},
                             "label": {"type": "string", "enum": ANSWERS}},
              "required": ["id", "label"], "additionalProperties": False}}},
          "required": ["items"], "additionalProperties": False}


def user_message(chunk: list[dict]) -> str:
    """The pairs of one call, numbered; a row whose set is all seven relations gets no
    candidates line (the hand-checked sets: a free choice)."""
    parts = []
    for i, r in enumerate(chunk, 1):
        cand = ("" if set(r["relation_set"]) == set(RELATIONS)
                else f" candidates: {{{', '.join(r['relation_set'])}}}")
        parts.append(f"[{i}]{cand}\na: {r['a']}\nb: {r['b']}")
    return f"Annotate these {len(chunk)} pairs.\n\n" + "\n\n".join(parts)


def parse_items(text: str) -> list[dict]:
    """The items of a reply; of a reply cut off mid-way, the complete ones."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?|```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        items, dec = [], json.JSONDecoder()
        m = re.search(r'"items"\s*:\s*\[', text)
        pos = m.end() if m else 0
        while m:
            while pos < len(text) and text[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                break
            try:
                o, pos = dec.raw_decode(text, pos)
            except json.JSONDecodeError:
                break
            items.append(o)
        return items
    items = obj.get("items", []) if isinstance(obj, dict) else obj
    return [o for o in items if isinstance(o, dict)]


def label_rows(client: Client, rows: list[dict], out_path, workers: int) -> None:
    """Label every row (id, a, b, relation_set) not yet in out_path, appending
    (id, label) as answers come in."""
    done = {r["id"] for r in iter_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    chunks = [todo[i:i + PAIRS_PER_CALL] for i in range(0, len(todo), PAIRS_PER_CALL)]
    print(f"{len(done)} pairs done, {len(todo)} to do in {len(chunks)} calls")
    lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "at", encoding="utf-8") if str(out_path).endswith(".gz") \
            else open(out_path, "a", encoding="utf-8") as f:
        def call(chunk):
            text, _ = client.generate(user_message(chunk))
            by_pos = {}
            for o in parse_items(text):
                if isinstance(o.get("id"), int) and 1 <= o["id"] <= len(chunk):
                    by_pos.setdefault(o["id"], o)
            with lock:
                for pos, r in enumerate(chunk, 1):
                    o = by_pos.get(pos)
                    if o is not None and o.get("label") in ANSWERS:
                        f.write(json.dumps({"id": r["id"], "label": o["label"]}) + "\n")
                f.flush()
        run_calls(chunks, call, workers)


def label_client(provider: str, model: str, prompt_file, *, effort, service_tier,
                 offline: bool) -> Client:
    return Client(provider, model, prompt(prompt_file) + "\n\n" + OUTPUT_FORMAT, SCHEMA,
                  prompt_name=prompt_file.stem, effort=effort, service_tier=service_tier,
                  offline=offline)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--dump-requests", metavar="FILE")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    rows = pools(read_jsonl(paths.PAIRS))[args.kind]
    client = label_client("openai", "gpt-6-luna", paths.PROMPTS / "natlog_annotation_v3.md",
                          effort="medium", service_tier="flex", offline=bool(args.dump_requests))
    if args.dump_requests:
        chunks = [rows[i:i + PAIRS_PER_CALL] for i in range(0, len(rows), PAIRS_PER_CALL)]
        dump_requests(client, [user_message(c) for c in chunks], args.dump_requests)
    else:
        label_rows(client, rows, paths.ANNOTATION / f"{args.kind}.jsonl.gz", args.workers)


if __name__ == "__main__":
    main()
