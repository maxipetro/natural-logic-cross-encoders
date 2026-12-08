"""Every number of the paper, from the saved predictions.

    python -m natural_logic.report        # -> results/metrics.json, results/numbers.tex

A number is <model>/<metric>. For our runs the model is the run id without its seed
(dual-head/set0.3/drop), and the value is the mean over the seeds that have
predictions; the reference models are nli-deberta-v3-large and laurer, the LLM judges
llm/<model>, and best-constant the best answer that ignores the pair. The paper reads
them through results/numbers.tex:

    \\nlnum{key}   mean            \\nlpm{key}   mean ± sd over seeds
    \\nlpct{key}   100 x mean      \\nlsd{key}   sd       \\nln{key}  number of seeds
    \\nlpctsd{key} 100 x sd

How the metrics are computed:

    sick7-f1, sick7-negation-f1, sick7-alternation-f1, sick-test-acc
        seven-way macro-F1 (over the relations present) / F1 / accuracy on SICK-7: the
        SICK test pairs (own order) whose label is fixed, a definite human label or the
        LLM's answer inside the human set
    fracas-single-acc, fracas-all-acc, med-acc, sicck-acc
        set accuracy: the prediction is one of the relations the annotation allows
    mnli-mm-acc, anli-acc, wanli-acc, lingnli-acc
        three-way accuracy, the seven-way prediction collapsed to its three-way class
    mnli-mm-eq-share    the share of MNLI-mm entailments predicted as equivalence
    agree-<source>-acc, all-<source>-acc
        three-way accuracy on the own test's pairs of one source (own order), on the
        pairs where the crowd and the LLM agree (agree) and on all pairs (all): the
        predicted class is one the label set allows
    own-test-ece        calibration error on the whole own test (union reading)
    far-errors, sick7-far-errors
        the share of errors whose relation differs from the label in two or more
        primitives, on the own test's agree pairs (own order) / on SICK-7
    philosophy-test-f1, philosophy-test-hard-f1
        seven-way macro-F1 on the philosophy test split and on its hard subset
    checked-<set>-acc, checked-<set>-<relation>-f1
        accuracy and F1 per relation on the 140 hand-checked theses / term theses

Our models' predictions on the benchmarks (SICK, FraCaS, MED, SICCK) and on the
hand-checked sets average the two orders, p(r | A, B) and p(converse r | B, A). The
reference models answer three-way: directly on the three-way sets, FraCaS and the own
test, and on SICK-7, MED and SICCK in both directions, mapped to one relation:
entailment both ways is equivalence, one way (neutral the other) forward or reverse,
neutral both ways independence, a contradiction in either direction alternation.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

from . import experiments, paths
from .data.label_policy import reading, resolve
from .evaluate.metrics import (THREE_WAY, best_constant, equivalence_share, expected_calibration_error,
                               f1_per_class, macro_f1, set_accuracy, three_way_accuracy)
from .evaluate.testsets import load as load_test
from .jsonl import iter_jsonl, read_jsonl
from .relations import ALTERNATION, CONVERSE, NEGATION, RELATIONS, SIGNATURE, index

SIG = np.array(SIGNATURE)
OWN_SOURCES = ("mnli-mismatched", "anli-test", "wanli-test", "lingnli-dev", "sick")
BENCHMARKS = ("fracas-single", "fracas-all", "med", "sicck")
# reference models, two directions -> relation: (A -> B verdict, B -> A verdict)
ENT, CON, NEU = 0, 1, 2
RULE = {(ENT, ENT): "equivalence", (ENT, NEU): "forward", (NEU, ENT): "reverse",
        (NEU, NEU): "independence"}          # any contradiction: alternation


def predictions(model: str, test: str):
    path = paths.predictions(model, test)
    if not path.exists():
        return None
    rows = read_jsonl(path)
    return np.array([r["p"] for r in rows]), np.array([r["q"] for r in rows])


def allowed_sets(rows) -> list[set[int]]:
    return [{index(x) for x in r["allowed"]} for r in rows]


def own_test_readings(rows, name: str):
    """(indices, label, label set) of the own test's rows under a reading."""
    rd = reading(name)
    idx, labels, sets = [], [], []
    for i, r in enumerate(rows):
        got = resolve(r, rd)
        if got is not None:
            idx.append(i)
            labels.append(index(got[0]))
            sets.append({index(x) for x in got[1]})
    return np.array(idx), np.array(labels), sets


def class_meets(pred3: np.ndarray, sets: list[set[int]]) -> np.ndarray:
    return np.array([bool({r for r in range(7) if THREE_WAY[r] == c} & s)
                     for c, s in zip(pred3, sets)])


def far_errors(pred: np.ndarray, gold: np.ndarray) -> float:
    """The share of errors that are two or more primitives away from the label."""
    wrong = pred != gold
    bits = np.abs(SIG[pred[wrong]] - SIG[gold[wrong]]).sum(1)
    return float((bits >= 2).mean())


def own_test_metrics(rows, pred3, pred7, probs=None) -> dict:
    """agree / all three-way accuracy per source (own order), SICK-7 and, for our
    models, the calibration error and the share of far errors."""
    out = {}
    group = np.array([r["source"].split(":")[0] for r in rows])
    own_order = np.array([not r["swapped"] for r in rows])
    for name in ("agree", "all"):
        idx, labels, sets = own_test_readings(rows, name)
        keep = own_order[idx]
        idx, labels, sets = idx[keep], labels[keep], [s for s, k in zip(sets, keep) if k]
        hit = class_meets(pred3[idx], sets)
        for source in OWN_SOURCES:
            m = group[idx] == source
            if m.any():
                out[f"{name}-{source}-acc"] = float(hit[m].mean())
                out[f"{name}-{source}-n"] = int(m.sum())
        if name == "agree":
            m = group[idx] == "sick"
            gold, pred = labels[m], pred7[idx][m]
            f1 = f1_per_class(pred, gold)
            out["sick7-f1"] = macro_f1(pred, gold)
            out["sick7-negation-f1"] = f1.get(NEGATION, float("nan"))
            out["sick7-alternation-f1"] = f1.get(ALTERNATION, float("nan"))
            out["sick-test-acc"] = float((pred == gold).mean())
            if probs is not None:
                out["sick7-far-errors"] = far_errors(pred, gold)
                out["far-errors"] = far_errors(pred7[idx], labels)
    if probs is not None:
        idx, _, sets = own_test_readings(rows, "union")
        right = np.array([int(p) in s for p, s in zip(probs[idx].argmax(1), sets)])
        out["own-test-ece"] = expected_calibration_error(probs[idx], right)
    return out


def our_metrics(model: str) -> dict:
    out = {}
    got = predictions(model, "own-test")
    if got is not None:
        pred7 = got[0].argmax(1)
        out.update(own_test_metrics(load_test("own-test"), THREE_WAY[pred7], pred7, probs=got[0]))
    for test in ("mnli-mm", "anli", "wanli", "lingnli"):
        got = predictions(model, test)
        if got is not None:
            gold3 = np.array([r["gold3"] for r in load_test(test)])
            out[f"{test}-acc"] = three_way_accuracy(got[0].argmax(1), gold3)
            if test == "mnli-mm":
                out["mnli-mm-eq-share"] = equivalence_share(got[0].argmax(1), gold3)
    for test in BENCHMARKS:
        got = predictions(model, test)
        if got is not None:
            averaged = (got[0] + got[1][:, list(CONVERSE)]) / 2
            out[f"{test}-acc"] = set_accuracy(averaged.argmax(1), allowed_sets(load_test(test)))
    got = predictions(model, "philosophy-test")
    if got is not None:
        rows = load_test("philosophy-test")
        gold, pred = np.array([index(r["relation"]) for r in rows]), got[0].argmax(1)
        hard = np.array([r["source"].startswith("llm-phil-hard") for r in rows])
        out["philosophy-test-f1"] = macro_f1(pred, gold)
        out["philosophy-test-hard-f1"] = macro_f1(pred[hard], gold[hard])
    for name in ("theses", "terms"):
        got = predictions(model, f"checked-{name}")
        if got is not None:
            averaged = (got[0] + got[1][:, list(CONVERSE)]) / 2
            out.update(checked_metrics(name, averaged.argmax(1)))
    return out


def checked_metrics(name: str, pred: np.ndarray) -> dict:
    gold = np.array([index(r["relation"]) for r in load_test(f"checked-{name}")])
    out = {f"checked-{name}-acc": float((pred == gold).mean())}
    for r, f1 in f1_per_class(pred, gold).items():
        out[f"checked-{name}-{RELATIONS[r]}-f1"] = f1
    return out


def rule(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A reference model's verdicts in both directions mapped to one relation."""
    return np.array([index(RULE.get((int(x), int(y)), "alternation"))
                     for x, y in zip(p.argmax(1), q.argmax(1))])


def reference_metrics(model: str) -> dict:
    out = {}
    got = predictions(model, "own-test")
    if got is not None:
        out.update(own_test_metrics(load_test("own-test"), got[0].argmax(1), rule(*got)))
    for test in ("mnli-mm", "anli", "wanli", "lingnli"):
        got = predictions(model, test)
        if got is not None:
            gold3 = np.array([r["gold3"] for r in load_test(test)])
            out[f"{test}-acc"] = float((got[0].argmax(1) == gold3).mean())
    for test in BENCHMARKS:
        got = predictions(model, test)
        if got is None:
            continue
        allowed = allowed_sets(load_test(test))
        if test.startswith("fracas"):
            out[f"{test}-acc"] = float(class_meets(got[0].argmax(1), allowed).mean())
        else:
            out[f"{test}-acc"] = set_accuracy(rule(*got), allowed)
    return out


def baseline_metrics() -> dict:
    out = {f"{test}-acc": best_constant(allowed_sets(load_test(test))) for test in BENCHMARKS}
    rows = load_test("own-test")
    sick = [i for i, r in enumerate(rows) if r["source"] == "sick" and not r["swapped"]]
    _, labels, _ = own_test_readings([rows[i] for i in sick], "agree")
    out["sick-test-acc"] = float(np.bincount(labels).max() / len(labels))
    return out


def llm_metrics() -> dict:
    out = {}
    for name in ("theses", "terms"):
        ids = [r["id"] for r in load_test(f"checked-{name}")]
        for path in sorted((paths.DATA / "llm" / "judges" / name).glob("*.jsonl")):
            answers = {r["id"]: r["label"] for r in iter_jsonl(path)}
            pred = np.array([index(answers[i]) if answers.get(i) in RELATIONS else -1 for i in ids])
            out.setdefault(f"llm/{path.stem}", {}).update(checked_metrics(name, pred))
    return out


def collect() -> dict[str, dict[str, list[float]]]:
    """model -> metric -> values (one per seed)."""
    table: dict = defaultdict(lambda: defaultdict(list))
    for run in experiments.runs():
        model = run.id.rsplit("/s", 1)[0]
        for metric, value in our_metrics(run.id).items():
            table[model][metric].append(value)
    for model in paths.REFERENCE_MODELS:
        for metric, value in reference_metrics(model).items():
            table[model][metric].append(value)
    for metric, value in baseline_metrics().items():
        table["best-constant"][metric].append(value)
    for model, metrics in llm_metrics().items():
        for metric, value in metrics.items():
            table[model][metric].append(value)
    return table


TEX_HEADER = r"""%% Generated by python -m natural_logic.report. Do not edit.
%% \nlnum{key} \nlpm{key} \nlsd{key} \nln{key} \nlpct{key} \nlpctsd{key}; an unknown key prints ??.
\providecommand\nlpickm[6]{\ensuremath{#1}}
\providecommand\nlpicksd[6]{\ensuremath{#2}}
\providecommand\nlpickn[6]{#3}
\providecommand\nlpickpct[6]{\ensuremath{#4}}
\providecommand\nlpickpm[6]{\ensuremath{#5}}
\providecommand\nlpickpctsd[6]{\ensuremath{#6}}
\providecommand\nlgetb[2]{\expandafter#2#1}
\providecommand\nlget[2]{\ifcsname nl:#1\endcsname
  \expandafter\nlgetb\csname nl:#1\expandafter\endcsname\csname nlpick#2\endcsname
  \else\textbf{??}\message{^^JWARNING: number `#1' undefined^^J}\fi}
\providecommand\nlnum[1]{\nlget{#1}{m}}
\providecommand\nlpm[1]{\nlget{#1}{pm}}
\providecommand\nlsd[1]{\nlget{#1}{sd}}
\providecommand\nln[1]{\nlget{#1}{n}}
\providecommand\nlpct[1]{\nlget{#1}{pct}}
\providecommand\nlpctsd[1]{\nlget{#1}{pctsd}}
\providecommand\nlset[7]{\expandafter\def\csname nl:#1\endcsname{{#2}{#3}{#4}{#5}{#6}{#7}}}
"""


def tex_line(key: str, values: list[float]) -> str:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    integer = all(float(v).is_integer() for v in values) and mean > 1
    m = f"{mean:.0f}" if integer else f"{mean:.3f}"
    s = "" if math.isnan(sd) else f"{sd:.3f}"
    pct = m if integer else f"{100 * mean:.1f}"
    pm = m if not s else f"{m} \\pm {s}"
    pctsd = "" if not s or integer else f"{100 * sd:.1f}"
    return f"\\nlset{{{key}}}{{{m}}}{{{s}}}{{{len(values)}}}{{{pct}}}{{{pm}}}{{{pctsd}}}"


def main():
    table = collect()
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "metrics.json").write_text(json.dumps(table, indent=1) + "\n")
    lines = [TEX_HEADER] + [tex_line(f"{model}/{metric}", values)
                            for model, metrics in sorted(table.items())
                            for metric, values in sorted(metrics.items())]
    (paths.RESULTS / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{paths.RESULTS / 'numbers.tex'}: {len(lines) - 1} numbers of {len(table)} models")


if __name__ == "__main__":
    main()
