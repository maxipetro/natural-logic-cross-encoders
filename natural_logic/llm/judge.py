"""LLMs on the two hand-checked philosophy test sets (the comparison of the paper).

    python -m natural_logic.llm.judge <theses|terms> <model> [--dump-requests FILE]

Each LLM gets the instructions in prompts/natlog_judge_philosophy_system.md (the
seven relations and the doxastic reading, as in the generation prompts) and 20 pairs
per call, with a free choice among the seven relations, at reasoning effort high. The
answers go to data/llm/judges/<set>/<model>.jsonl (id, label).

    model              provider     note
    gpt-6-luna         openai
    gpt-6.1-terra      openai
    gpt-6.1-sol        openai       flex tier
    gpt-6.2-sol        openai
    gpt-6.2-astra      openai
    claude-haiku-5-5   anthropic
    claude-sonnet-5-5  anthropic
    claude-opus-5-5    anthropic
"""
from __future__ import annotations

import argparse

from .. import paths
from ..jsonl import read_jsonl
from ..relations import RELATIONS
from .annotate import PAIRS_PER_CALL, label_client, label_rows, user_message
from .client import dump_requests

MODELS = {"gpt-6-luna": ("openai", None), "gpt-6.1-terra": ("openai", None),
          "gpt-6.1-sol": ("openai", "flex"), "gpt-6.2-sol": ("openai", None),
          "gpt-6.2-astra": ("openai", None), "claude-haiku-5-5": ("anthropic", None),
          "claude-sonnet-5-5": ("anthropic", None), "claude-opus-5-5": ("anthropic", None)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=["theses", "terms"])
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--dump-requests", metavar="FILE")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    provider, tier = MODELS[args.model]
    rows = [{**r, "relation_set": list(RELATIONS)}
            for r in read_jsonl(paths.CHECKED / f"{args.set}.jsonl")]
    client = label_client(provider, args.model, paths.PROMPTS / "natlog_judge_philosophy_system.md",
                          effort="high", service_tier=tier, offline=bool(args.dump_requests))
    if args.dump_requests:
        chunks = [rows[i:i + PAIRS_PER_CALL] for i in range(0, len(rows), PAIRS_PER_CALL)]
        dump_requests(client, [user_message(c) for c in chunks], args.dump_requests)
    else:
        label_rows(client, rows, paths.DATA / "llm" / "judges" / args.set / f"{args.model}.jsonl",
                   args.workers)


if __name__ == "__main__":
    main()
