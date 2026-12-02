"""Generate pairs of philosophical theses with an LLM, and merge the term-thesis runs.

    python -m natural_logic.llm.philosophy generate --topics FILE --out FILE [options]
    python -m natural_logic.llm.philosophy merge-terms      # the term runs -> terms.jsonl.gz

One call per topic (a PhilPapers category, 'A > B > C'). The call asks for 14 pairs of
theses about the topic with given label counts (balanced, or weighted with
--label-weights) and lists up to 8 theses already written for related topics (its
siblings, parent and children), so that neighbouring topics do not repeat the same
debates. The topics run in an order shuffled with seed 13. The answer's pairs are
appended to --out as rows (a, b, relation, source, weight, topic); every raw answer is
kept in <out>.raw.jsonl and every left-out pair, with the reason, in <out>.rejected.jsonl.
A pair is left out when it repeats one already written, and, unless --keep-all, when
a sentence is shorter than --min-words words or longer than 60, or both sides are the
same. A rerun continues with the topics not yet done (<out>.progress.jsonl).

The runs of the shipped corpora (data/llm/philosophy/; topic files in its topics/):

    theses   --topics topics/philpapers.txt --model gpt-6-luna --effort medium
             --prompt prompts/natlog_philosophy_system.md
    terms    --model gpt-6.1-sol --effort medium --service-tier flex
             --prompt prompts/natlog_philosophy_terms_system.md, and
               pilot          --topics topics/terms_pilot.txt
               full           --topics topics/terms_full.txt
               rerun_length   --topics topics/terms_rerun_length.txt --keep-all
               focus_<arm>    --topics topics/terms_focus.txt --keep-all
                              --append-prompt prompts/natlog_philosophy_terms_focus.md
                              --append-prompt prompts/natlog_philosophy_terms_<arm>.md
                              --label-weights negation=4,equivalence=4,alternation=3
             for arm in heldout_terms and heldout_pairs_only; merge-terms joins them.

The terms runs cover only topics of the theses' training split (natural_logic.data.philosophy).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import unicodedata
from collections import defaultdict
from pathlib import Path

from .. import paths
from ..jsonl import iter_jsonl, write_jsonl
from ..relations import RELATIONS
from .client import Client, prompt, run_calls

PAIRS_PER_CALL = 14
RELATED_EXAMPLES = 8
SEED = 13
MAX_OUTPUT_TOKENS = {"openai": 64000, "anthropic": 20000}
SCHEMA = {"type": "object",
          "properties": {"pairs": {"type": "array", "items": {
              "type": "object",
              "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                             "relation": {"type": "string", "enum": list(RELATIONS)},
                             "phenomenon": {"type": "string"}},
              "required": ["a", "b", "relation", "phenomenon"], "additionalProperties": False}}},
          "required": ["pairs"], "additionalProperties": False}
OUTPUT_NOTE = """

# Output format for this run (overrides the format above)

Answer the four questions Q1 to Q4 silently for every pair, but do not output them. Each pair has only the fields "a", "b", "relation" and "phenomenon":

{"pairs": [{"a": "<first thesis>", "b": "<second thesis>", "relation": "<label>", "phenomenon": "<2-6 word tag of the construction route>"}, ...]}"""
TERM_RUNS = ("pilot", "full", "rerun_length", "focus_heldout_terms", "focus_heldout_pairs_only")


def label_counts(n: int, weights: dict[str, float], rng: random.Random) -> dict[str, int]:
    """n split over the labels in proportion to the weights (largest remainder, ties
    broken at random)."""
    tot = sum(weights.values())
    exact = {l: n * w / tot for l, w in weights.items()}
    counts = {l: int(x) for l, x in exact.items()}
    rest = sorted(exact, key=lambda l: (exact[l] - counts[l], rng.random()), reverse=True)
    for l in rest[: n - sum(counts.values())]:
        counts[l] += 1
    return {l: c for l, c in counts.items() if c}


def related_topics(topics: list[str]) -> dict[str, list[str]]:
    """Each topic's siblings, children and parent among the topics."""
    parent = {t: t.rsplit(" > ", 1)[0] if " > " in t else None for t in topics}
    children = defaultdict(list)
    for t, p in parent.items():
        if p is not None:
            children[p].append(t)
    rel = {}
    for t in topics:
        p = parent[t]
        cand = (children[p] if p is not None else []) + children[t] + [p]
        rel[t] = [u for u in dict.fromkeys(cand) if u in parent and u != t]
    return rel


def user_message(topic: str, counts: dict[str, int], avoid_related: list[str]) -> str:
    lines = [f"Topic: {topic}", "", f"Write exactly {sum(counts.values())} pairs of "
             "philosophical theses about this topic with these label counts:"]
    lines += [f"- {l}: {c}" for l, c in counts.items()]
    if avoid_related:
        lines += ["", "Theses already in the dataset for neighbouring topics. Do not reuse "
                  "them or their debates' standard pairings; find debates specific to "
                  "this topic:"] + [f"- {s}" for s in avoid_related]
    lines += ["", "Mix the labels in the output order; do not group pairs by label."]
    return "\n".join(lines)


def parse_pairs(text: str) -> list[dict]:
    """The pairs of a reply; of a reply cut off mid-way, the complete ones."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?|```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'"pairs"\s*:\s*\[', text)
        pos = m.end() if m else text.find("[") + 1
        dec, pairs = json.JSONDecoder(), []
        while 0 < pos < len(text):
            while pos < len(text) and text[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                break
            try:
                o, pos = dec.raw_decode(text, pos)
            except json.JSONDecodeError:
                break
            pairs.append(o)
        return [p for p in pairs if isinstance(p, dict)]
    pairs = obj.get("pairs", []) if isinstance(obj, dict) else obj
    return [p for p in pairs if isinstance(p, dict)]


def norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def rejection(p: dict, min_words: int) -> str | None:
    a, b = p.get("a"), p.get("b")
    if p.get("relation") not in RELATIONS:
        return "bad-label"
    if not isinstance(a, str) or not isinstance(b, str):
        return "missing-sentence"
    if norm(a) == norm(b):
        return "identical"
    for s in (a, b):
        if not min_words <= len(s.split()) <= 60 or "\n" in s:
            return "length"
    return None


def generate(args) -> None:
    system = prompt(args.prompt, *args.append_prompt) + OUTPUT_NOTE
    weights = {l: 1.0 for l in RELATIONS}
    for kv in filter(None, args.label_weights.split(",")):
        k, v = kv.split("=")
        weights[k.strip()] = float(v)
    topics = [t.strip() for t in Path(args.topics).read_text(encoding="utf-8").splitlines()]
    topics = [(i, t) for i, t in enumerate(topics) if t and not t.startswith("#")]
    related = related_topics([t for _, t in topics])
    jobs = random.Random(f"{SEED}:order:0").sample(topics, len(topics))

    out = Path(args.out)
    progress = out.with_name(out.name + ".progress.jsonl")
    done = {r["job"] for r in iter_jsonl(progress)} if progress.exists() else set()
    seen, by_topic = set(), defaultdict(list)
    for r in (iter_jsonl(out) if out.exists() else []):
        seen.add((norm(r["a"]), norm(r["b"])))
        by_topic[r["topic"]] += [r["a"], r["b"]]
    for t in by_topic:
        by_topic[t] = list(dict.fromkeys(by_topic[t]))
    jobs = [j for j in jobs if f"0:{j[0]}" not in done]
    print(f"{len(done)} topics done, {len(jobs)} to go")

    provider = "anthropic" if args.model.startswith("claude") else "openai"
    client = Client(provider, args.model, system, SCHEMA, prompt_name=Path(args.prompt).stem,
                    effort=args.effort, service_tier=args.service_tier,
                    max_output_tokens=MAX_OUTPUT_TOKENS[provider], offline=bool(args.dump_requests))
    lock = threading.Lock()

    def request(job) -> str:
        i, topic = job
        rng = random.Random(f"{SEED}:0:{i}")
        counts = label_counts(PAIRS_PER_CALL, weights, rng)
        rng.choice(range(16)), rng.choice(range(4))   # draws of an unused register option
        with lock:
            near = [s for u in related[topic] for s in by_topic[u]]
            avoid = rng.sample(near, min(RELATED_EXAMPLES, len(near)))
        return user_message(topic, counts, avoid)

    if args.dump_requests:
        with open(args.dump_requests, "w", encoding="utf-8") as f:
            f.write(json.dumps({"request": client.request(request(jobs[0]))},
                               ensure_ascii=False, sort_keys=True) + "\n")
        print(f"the first request body -> {args.dump_requests} (no API calls)")
        return

    files = {k: open(out.with_name(out.name + suffix), "a", encoding="utf-8")
             for k, suffix in (("out", ""), ("raw", ".raw.jsonl"), ("rejected", ".rejected.jsonl"),
                               ("progress", ".progress.jsonl"))}

    def call(job):
        i, topic = job
        text, usage = client.generate(request(job))
        with lock:
            files["raw"].write(json.dumps({"job": f"0:{i}", "topic": topic, "model": args.model,
                                           "usage": usage, "text": text}, ensure_ascii=False) + "\n")
            pairs = parse_pairs(text)
            if not pairs:
                return            # not marked done: a rerun retries the topic
            written = 0
            for q in pairs:
                why = None if args.keep_all else rejection(q, args.min_words)
                key = (norm(q.get("a", "")), norm(q.get("b", "")))
                why = why or ("duplicate" if key in seen else None)
                if why:
                    files["rejected"].write(json.dumps({**q, "reject": why, "topic": topic},
                                                       ensure_ascii=False) + "\n")
                    continue
                seen.add(key)
                tag = re.sub(r"[^a-z0-9]+", "-", str(q.get("phenomenon", "")).lower()).strip("-")
                files["out"].write(json.dumps(
                    {"a": q["a"].strip(), "b": q["b"].strip(), "relation": q["relation"],
                     "source": f"llm-phil/{provider}/{args.model}/effort-{args.effort}/{tag or 'misc'}",
                     "weight": 1.0, "topic": topic}, ensure_ascii=False) + "\n")
                written += 1
                for s in (q["a"].strip(), q["b"].strip()):
                    if s not in by_topic[topic]:
                        by_topic[topic].append(s)
            files["progress"].write(json.dumps({"job": f"0:{i}", "topic": topic,
                                                "returned": len(pairs), "written": written,
                                                "usage": usage}) + "\n")
            for f in files.values():
                f.flush()

    run_calls(jobs, call, args.workers)
    for f in files.values():
        f.close()


def merge_terms() -> None:
    """The term runs, in order, into data/llm/philosophy/terms.jsonl.gz. A pair whose
    normalised (a, b) an earlier row already has is a repeat and goes to
    terms.repeats.jsonl.gz instead."""
    def key(s: str) -> str:
        s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()
        return s[:-1] if s.endswith(".") else s
    seen, kept, repeats = {}, [], []
    for run in TERM_RUNS:
        for r in iter_jsonl(paths.PHILOSOPHY / "runs" / f"{run}.jsonl.gz"):
            k = (key(r["a"]), key(r["b"]))
            if k in seen:
                repeats.append({**r, "file": f"{run}.jsonl", "repeat_of_file": seen[k]})
            else:
                seen[k] = f"{run}.jsonl"
                kept.append(r)
    write_jsonl(paths.PHILOSOPHY / "terms.jsonl.gz", kept)
    write_jsonl(paths.PHILOSOPHY / "terms.repeats.jsonl.gz", repeats)
    print(f"terms: {len(kept)} pairs, {len(repeats)} repeats")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--topics", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--prompt", type=Path, required=True)
    g.add_argument("--append-prompt", type=Path, action="append", default=[])
    g.add_argument("--effort", default="medium")
    g.add_argument("--service-tier")
    g.add_argument("--label-weights", default="")
    g.add_argument("--keep-all", action="store_true")
    g.add_argument("--min-words", type=int, default=3)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--dump-requests", metavar="FILE")
    sub.add_parser("merge-terms")
    args = ap.parse_args()
    generate(args) if args.step == "generate" else merge_terms()


if __name__ == "__main__":
    main()
