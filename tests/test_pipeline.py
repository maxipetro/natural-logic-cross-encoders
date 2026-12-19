"""End to end on a tiny random DeBERTa (CPU): train one run, predict every test set,
compute the report.

    CUDA_VISIBLE_DEVICES="" python tests/test_pipeline.py

Needs only the tokenizer of pretrained/deberta-v3-large (python -m natural_logic.data.download).
"""
from __future__ import annotations

import dataclasses
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoTokenizer, DebertaV2Config, DebertaV2Model  # noqa: E402

from natural_logic import classify, experiments, paths, report, train  # noqa: E402
from natural_logic.evaluate import predict  # noqa: E402
from natural_logic.jsonl import write_jsonl  # noqa: E402
from natural_logic.relations import RELATIONS, converse_names  # noqa: E402

SENTENCES = ["A man is sitting.", "A man is not sitting.", "A dog runs.", "An animal runs.",
             "Every child plays.", "No child plays.", "The door is open.", "The door is closed."]


def row(a, b, relation, relation_set=None, swapped=False, source="mnli-mismatched:fiction"):
    """A corpus row of a natural NLI pair whose LLM answer lies inside the human set."""
    rs = relation_set or [relation]
    return {"a": a, "b": b, "relation": relation, "relation_set": rs, "forced": rs[-1],
            "label_source": "llm", "human": "entailment", "human_set": rs, "llm": relation,
            "set_kind": "entail" if len(rs) > 1 else None,
            "llm_verdict": "inside" if len(rs) > 1 else None, "base_label_source": None,
            "swapped": swapped, "source": source, "weight": 0.5}


def corpus(n: int, rng: random.Random) -> list[dict]:
    out = []
    for _ in range(n):
        a, b = rng.sample(SENTENCES, 2)
        rel = rng.choice(RELATIONS)
        out.append(row(a, b, rel))
    out.append(row("A man sleeps.", "A person sleeps.", "forward", ["equivalence", "forward"]))
    return out


def main():
    rng = random.Random(0)
    tmp = Path(tempfile.mkdtemp())
    tokenizer = AutoTokenizer.from_pretrained(paths.BASE_MODEL)
    config = DebertaV2Config(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                             num_attention_heads=2, intermediate_size=64)
    DebertaV2Model(config).save_pretrained(tmp / "tiny")
    tokenizer.save_pretrained(tmp / "tiny")
    paths.BASE_MODEL, paths.BUILDS, paths.TESTS = tmp / "tiny", tmp / "builds", tmp / "tests"
    paths.RUNS, paths.RESULTS = tmp / "runs", tmp / "results"
    paths.REFERENCE_MODELS, paths.DATA = {}, tmp

    for split, n in (("train", 200), ("dev", 40)):
        write_jsonl(paths.build_file("corpus", split), corpus(n, rng))
    test = corpus(30, rng) + [row("A man is sitting.", "A man is standing.", "alternation",
                                  ["negation", "alternation"], source="sick")]
    test += [{**r, "a": r["b"], "b": r["a"], "swapped": True,
              "relation": converse_names([r["relation"]])[0],
              "relation_set": converse_names(r["relation_set"])} for r in test]
    tests = {"own-test": test, "philosophy-test": corpus(20, rng),
             "checked-theses": [{**r, "id": f"p{i}"} for i, r in enumerate(corpus(14, rng))],
             "checked-terms": [{**r, "id": f"t{i}"} for i, r in enumerate(corpus(14, rng))]}
    for name in ("mnli-mm", "anli", "wanli", "lingnli"):
        tests[name] = [{"a": r["a"], "b": r["b"], "gold3": i % 3} for i, r in enumerate(corpus(20, rng))]
    for name in ("fracas-single", "fracas-all", "med", "sicck"):
        tests[name] = [{"a": r["a"], "b": r["b"], "allowed": r["relation_set"]} for r in corpus(20, rng)]
    for name, rows in tests.items():
        write_jsonl(paths.TESTS / f"{name}.jsonl", rows)

    for arch in ("dual-head", "primitive-only-bce", "bi-encoder", "hierarchical"):
        run = dataclasses.replace(experiments.run(f"{arch}/set0.3/drop/s13" if arch != "primitive-only-bce"
                                                  else "primitive-only-bce/set/drop/s13"), epochs=1)
        train.train(run)
        model, _ = predict.load(paths.run_dir(run.id), str(paths.BASE_MODEL))
        collate = predict.Collator(tokenizer, predict.MAX_LENGTH, separate=arch == "bi-encoder")
        predict.save(run.id, lambda x: model.eval()(**x).relation_logits, collate,
                     predict.torch.device("cpu"))
        metrics = report.our_metrics(run.id)
        assert {"sick7-f1", "agree-sick-acc", "own-test-ece", "mnli-mm-acc", "fracas-all-acc",
                "philosophy-test-hard-f1", "checked-terms-acc"} <= set(metrics), sorted(metrics)
        print(arch, "ok:", len(metrics), "metrics")
    report.main()
    print("numbers.tex:", (paths.RESULTS / "numbers.tex").read_text().count("\\nlset"), "numbers")

    # your own data: plain rows, some with a label set
    plain = [{"a": r["a"], "b": r["b"], "relation": r["relation"]} for r in corpus(60, rng)]
    plain[0]["relation_set"] = ["equivalence", "forward"]
    plain[0]["relation"] = "forward"
    write_jsonl(tmp / "mine" / "train.jsonl", plain)
    write_jsonl(tmp / "mine" / "dev.jsonl", plain[:20])
    train.fit(tmp / "mine" / "train.jsonl", tmp / "mine" / "dev.jsonl", tmp / "runs" / "mine",
              "single-head-linear", epochs=1)
    got = classify.Classifier(tmp / "runs" / "mine")(["A man is sitting."], ["A man is not sitting."])
    assert got[0]["relation"] in RELATIONS and abs(sum(got[0]["probabilities"].values()) - 1) < 1e-2
    print("own data ok:", got[0]["relation"])

    # a released model: model.safetensors instead of model.pt (release/export.py), loaded
    # from its own config.json without the pretrained encoder
    from safetensors.torch import save_file
    released = tmp / "released"
    released.mkdir()
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (released / f).write_bytes((tmp / "runs" / "mine" / f).read_bytes())
    state = predict.torch.load(tmp / "runs" / "mine" / "model.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in state.items()}, released / "model.safetensors")
    paths.BASE_MODEL = tmp / "missing"
    again = classify.Classifier(released)(["A man is sitting."], ["A man is not sitting."])
    assert again == got, (again, got)
    print("released format ok")


if __name__ == "__main__":
    main()
