"""The LLM calls of every LLM step: OpenAI (Responses API) and Anthropic (Messages API).

The system prompt is static for a whole run and is marked for caching when it reaches
the model's minimum cacheable size; the user message changes per call. Every reply is
parsed as JSON against a schema. With `--dump-requests FILE` a step writes the exact
request bodies of a fresh run and makes no API call (caching then assumed on).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def min_cache_tokens(provider: str, model: str) -> int:
    """The minimum cacheable prefix of a model (2026-10)."""
    if provider == "openai":
        return 1024
    for keys, n in ((("opus-5", "sonnet-5-5", "fable", "mythos-5"), 512),
                    (("opus-4-6", "opus-4-5", "haiku-4-5"), 4096),
                    (("mythos-preview", "opus-4-7", "haiku-3-5"), 2048),
                    (("opus-4-8", "sonnet-5", "sonnet-4", "opus-4"), 1024)):
        if any(k in model.lower() for k in keys):
            return n
    return 4096


class Client:
    """One model with one system prompt, schema and settings."""

    def __init__(self, provider: str, model: str, system: str, schema: dict, *,
                 prompt_name: str, effort: str | None = None, service_tier: str | None = None,
                 max_output_tokens: int = 16000, offline: bool = False):
        self.provider, self.model, self.system, self.schema = provider, model, system, schema
        self.prompt_name, self.effort, self.service_tier = prompt_name, effort, service_tier
        self.max_output_tokens = max_output_tokens
        self.cache = True
        self.explicit_cache = True     # OpenAI: off if the model rejects explicit caching
        if offline:
            return
        if provider == "openai":
            import openai
            self.errors = openai.BadRequestError
            self.client = openai.OpenAI(max_retries=8)
            n = self.client.responses.input_tokens.count(model=model, input=self.input()).input_tokens
        else:
            import anthropic
            self.client = anthropic.Anthropic(max_retries=8)
            n = self.client.messages.count_tokens(
                model=model, system=self.system_blocks(),
                messages=[{"role": "user", "content": "x"}],
                output_config=self.output_config()).input_tokens
        self.cache = n >= min_cache_tokens(provider, model)
        print(f"[cache] system prompt {n} tokens -> {'cached' if self.cache else 'not cached'}",
              file=sys.stderr)

    # -- request bodies ----------------------------------------------------------
    def input(self, user: str | None = None) -> list[dict]:
        dev = {"type": "input_text", "text": self.system}
        if self.cache and self.explicit_cache:
            dev["prompt_cache_breakpoint"] = {"mode": "explicit"}
        items = [{"role": "developer", "content": [dev]}]
        if user is not None:
            items.append({"role": "user", "content": [{"type": "input_text", "text": user}]})
        return items

    def system_blocks(self) -> list[dict]:
        block = {"type": "text", "text": self.system}
        if self.cache:
            block["cache_control"] = {"type": "ephemeral", "ttl": "5m"}
        return [block]

    def output_config(self) -> dict:
        config = {"format": {"type": "json_schema", "schema": self.schema}}
        if self.effort:
            config["effort"] = self.effort
        return config

    def request(self, user: str) -> dict:
        if self.provider == "anthropic":
            return dict(model=self.model, max_tokens=self.max_output_tokens,
                        system=self.system_blocks(),
                        messages=[{"role": "user", "content": user}],
                        output_config=self.output_config())
        kw = {"prompt_cache_key": "natlog-gen-" + self.prompt_name}
        if self.explicit_cache:
            kw["prompt_cache_options"] = {"mode": "explicit"}
        if self.effort:
            kw["reasoning"] = {"effort": self.effort}
        if self.service_tier:
            kw["service_tier"] = self.service_tier
        return dict(model=self.model, input=self.input(user),
                    max_output_tokens=self.max_output_tokens,
                    text={"format": {"type": "json_schema", "name": "natlog_pairs",
                                     "schema": self.schema, "strict": True}}, **kw)

    # -- calls -------------------------------------------------------------------
    def generate(self, user: str) -> tuple[str, dict]:
        """The reply text and its token usage (input, cache_read, cache_write, output)."""
        if self.provider == "anthropic":
            r = self.client.messages.create(**self.request(user))
            u = r.usage
            return ("".join(b.text for b in r.content if b.type == "text"),
                    {"input": u.input_tokens, "cache_read": u.cache_read_input_tokens or 0,
                     "cache_write": u.cache_creation_input_tokens or 0, "output": u.output_tokens})
        try:
            r = self.client.responses.create(**self.request(user))
        except self.errors as e:
            if self.explicit_cache and "prompt_cache" in str(e):
                self.explicit_cache = False
                return self.generate(user)
            raise
        u = r.usage
        read = getattr(u.input_tokens_details, "cached_tokens", 0) or 0
        write = getattr(u.input_tokens_details, "cache_write_tokens", 0) or 0
        return r.output_text, {"input": u.input_tokens - read - write, "cache_read": read,
                               "cache_write": write, "output": u.output_tokens}


def dump_requests(client: Client, users: list[str], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for n, user in enumerate(users):
            f.write(json.dumps({"call": n, "request": client.request(user)},
                               ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(users)} request bodies -> {path} (no API calls)")


def run_calls(jobs: list, call, workers: int) -> None:
    """call(job) for every job; the first alone, so that it writes the prompt cache
    once, the rest in parallel. A failing call is reported and left undone."""
    def safe(job):
        try:
            call(job)
        except Exception as e:  # noqa: BLE001 (a rerun retries the job)
            print(f"[error] {job!r:.80}: {type(e).__name__}: {e}", file=sys.stderr)
    if not jobs:
        return
    safe(jobs[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(safe, j) for j in jobs[1:]]):
            f.result()


def prompt(*files: Path) -> str:
    """A system prompt: the files' texts, stripped, joined by a blank line."""
    return "\n\n".join(Path(f).read_text(encoding="utf-8").strip() for f in files)
