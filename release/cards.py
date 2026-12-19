"""Write the model and dataset cards of the Hugging Face release.

    python release/cards.py            # -> release/cards/<repository>.md

Every number comes from results/metrics.json (python -m natural_logic.report) and the
counts from the builds in data/, so the cards agree with the paper's numbers.tex.
Set common.ARXIV once the paper is announced, run this again and upload the cards
(release/upload.py cards).
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import common as C  # noqa: E402
from natural_logic.relations import RELATIONS  # noqa: E402

METRICS = json.loads((ROOT / "results" / "metrics.json").read_text())
GENERAL, PHIL = C.MODELS["deberta-v3-large-natural-logic"], C.MODELS["deberta-v3-large-natural-logic-philosophy"]
CORPUS_ID, PHIL_ID = C.model_id("natural-logic-corpus"), C.model_id("natural-logic-philosophy")
GENERAL_ID = C.model_id("deberta-v3-large-natural-logic")
PHIL_MODEL_ID = C.model_id("deberta-v3-large-natural-logic-philosophy")

SYMBOLS = {"equivalence": "≡", "forward": "⊏", "reverse": "⊐", "negation": "^",
           "alternation": "|", "cover": "‿", "independence": "#"}
RELATION_TABLE = """| index | relation | symbol | A and B ... |
|---|---|---|---|
| 0 | equivalence | ≡ | entail each other |
| 1 | forward | ⊏ | A entails B, but not conversely |
| 2 | reverse | ⊐ | B entails A, but not conversely |
| 3 | negation | ^ | exactly one of them is true |
| 4 | alternation | \\| | cannot both be true, but can both be false |
| 5 | cover | ‿ | cannot both be false, but can both be true |
| 6 | independence | # | none of the above |"""


def num(model: str, key: str, sd: bool = True) -> str:
    """A metric in percent: mean ± sd over seeds, or the single value."""
    v = METRICS[model][key]
    v = v if isinstance(v, list) else [v]
    mean = 100 * statistics.mean(v)
    if sd and len(v) > 1:
        return f"{mean:.1f} ± {100 * statistics.stdev(v):.1f}"
    return f"{mean:.1f}"


def per_seed(model: str, key: str) -> str:
    return " / ".join(f"{100 * x:.1f}" for x in METRICS[model][key])


def front(meta: dict, extra: str = "") -> str:
    """The YAML header; extra is appended to it as it is (the dataset configs)."""
    lines = ["---"]
    for k, v in meta.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            lines += [f"- {x}" for x in v]
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines) + "\n" + extra + "---\n"


def citation_block() -> str:
    return f"## Citation\n\n```bibtex\n{C.citation()}\n```\n"


USAGE = """## Usage

The model has its own heads on top of the encoder, so it is loaded with the paper's code,
not with `transformers` alone.

```bash
pip install git+{github}
```

```python
from natural_logic.classify import Classifier

clf = Classifier("{mid}")          # seed {seed}; "{mid}/seed42" is seed 42
clf(["A man is sitting.", "A dog runs."], ["A man is not sitting.", "An animal runs."])
# [{{"relation": "...", "probabilities": {{"equivalence": ..., "forward": ..., ...}}}}, ...]
```

From the command line, with one pair per line (`{{"a": ..., "b": ...}}`):

```bash
python -m natural_logic.classify {mid} pairs.jsonl > predictions.jsonl
```

The order of the sentences matters. By default the classifier averages both orders,
p(r | A, B) and p(converse of r | B, A), so that (A, B) and (B, A) always get converse
relations (forward and reverse swap, the others stay). `Classifier(..., both_orders=False)`
or `--one-order` uses (A, B) alone. Pairs are truncated to 96 tokens, as in training.

To finetune the model on your own data (rows `a`, `b`, `relation`, optionally
`relation_set`):

```bash
python -m natural_logic.train --train train.jsonl --dev dev.jsonl --out runs/mine \\
    --arch dual-head --init-from {mid}
```
"""

FILES = """## Files

The top level holds seed {seed}. Every seed of the paper is also in its own folder
(`seed13/`, `seed42/`, `seed7/`); the paper reports the mean over the three.

- `model.safetensors`: the state dict of `natural_logic.model.architectures.DualHead`,
  the DeBERTa-v3-large encoder with two heads on the final `[CLS]` state. The relation
  head (an MLP) predicts the seven relations. The primitive head (an MLP) predicts the
  four primitives of natural logic (forward inclusion, reverse inclusion, exclusion,
  exhaustion), decoded into the seven relations. It is trained next to the relation
  head and is not used for the prediction.
- `config.json`: the architecture, the maximum length, the selected epoch, its dev
  score, the run id and the encoder's config.
- `tokenizer.json`, `tokenizer_config.json`: DeBERTa-v3-large's tokenizer.
"""


def results_table(general: str, phil: str) -> str:
    """The columns of the paper's comparison with other models (Table 8)."""
    cols = [("MNLI-mm", "mnli-mm-acc"), ("ANLI", "anli-acc"), ("WANLI", "wanli-acc"),
            ("LingNLI", "lingnli-acc"), ("FraCaS (1 premise)", "fracas-single-acc"),
            ("FraCaS (all)", "fracas-all-acc"), ("SICK-7", "sick-test-acc"),
            ("MED", "med-acc"), ("SICCK", "sicck-acc")]
    rows = [(general, GENERAL), (phil, PHIL),
            ("cross-encoder/nli-deberta-v3-large", "nli-deberta-v3-large"),
            ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "laurer")]
    out = ["| model | " + " | ".join(c for c, _ in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for name, m in rows:
        out.append(f"| {name} | " + " | ".join(num(m, k) for _, k in cols) + " |")
    return "\n".join(out)


def general_card() -> str:
    meta = {"license": "mit", "language": ["en"], "library_name": "pytorch",
            "pipeline_tag": "text-classification", "base_model": "microsoft/deberta-v3-large",
            "datasets": [CORPUS_ID],
            "tags": ["natural-language-inference", "natural-logic", "cross-encoder", "deberta-v3"]}
    return front(meta) + f"""
# DeBERTa-v3-large for natural logic

A cross-encoder that classifies an ordered sentence pair (A, B) into the seven relations
of MacCartney and Manning's natural logic, instead of the three labels of natural
language inference (entailment, contradiction, neutral). It tells equivalence from
entailment, and the denial of a sentence (negation) from a merely incompatible sentence
(alternation). It is the model released with the paper {C.paper_link()}. Code, corpus
and every experiment: {C.GITHUB}.

{RELATION_TABLE}

{USAGE.format(github=C.GITHUB, mid=GENERAL_ID, seed=C.DEFAULT_SEED)}
{FILES.format(seed=C.DEFAULT_SEED)}
## Training

The model was trained on the seven-way corpus [{CORPUS_ID}](https://huggingface.co/datasets/{CORPUS_ID})
(MNLI, WANLI, LingNLI, ANLI, SICK, MRPC and PAWS-Wiki pairs, manufactured pairs and a
synthetic corpus). The human annotation of an NLI pair only fixes a set of relations
(an entailment is an equivalence or a forward entailment), and an LLM (gpt-6-luna)
decided which member holds. Pairs where the LLM's answer lies outside the human set
were left out (the policy *drop*), except MRPC pairs, which take the LLM's answer.

The loss on a pair with a label set S and an LLM label y is the set loss
−log Σ_{{r∈S}} p(r) plus 0.3 times the cross-entropy on y (Set+LLM 0.3 in the paper).
Definite pairs take the cross-entropy. The decoded primitive head is trained with the
same loss, weighted by 0.3.

The encoder is `microsoft/deberta-v3-large`. AdamW, learning rate 1e-5 for the encoder
and 3e-5 for the heads, weight decay 0.01, linear schedule with 10% warm-up, batch size
64, 3 epochs, pairs truncated to 96 tokens, bf16. Every relation is sampled equally
often, and every pair is swapped to its converse with probability 1/2. The checkpoint is
the epoch with the best seven-way macro-F1 on the development split. The three seeds
are 13, 42 and 7.

## Results

Accuracy in %, from the paper. The three-way test sets count a seven-way prediction as
correct if it lies in the gold label's class ({{≡, ⊏}} for entailment, {{^, |}} for
contradiction, the rest for neutral). FraCaS, MED and SICCK are benchmarks of logical
inference. SICK-7 is the seven-way accuracy on the SICK test pairs whose two annotated
directions fix the relation. The reference models are three-way models of the same
size.

{results_table("this model (mean ± sd over 3 seeds)", "its philosophy finetune")}

The paper also reports every other architecture, label treatment and policy, the
agreement subsets of the test sets and the per-relation F1 (all in the GitHub
repository's `results/numbers.tex`).

## Limitations

- The labels of most training pairs were decided by an LLM. They were checked by hand
  only in samples, and the LLM reads some pairs more strictly than the human annotators.
- The labels follow a strict reading: both sentences describe one scene, and only
  literal meaning and settled facts count, not plausibility or implicature. The model
  may disagree with readers who infer more.
- English only, and pairs longer than 96 tokens are truncated.

## License

The model is released under the MIT license, like DeBERTa-v3. Its training data is
CC BY-NC-SA 4.0 (it contains text from SICK and ANLI).

{citation_block()}"""


def phil_table() -> str:
    rows = [("general model", GENERAL), ("this model (philosophy finetune)", PHIL)]
    llms = {"gpt-6-luna": "gpt-6-luna", "gpt-6.1-terra": "gpt-6.1-terra", "gpt-6.1-sol": "gpt-6.1-sol",
            "gpt-6.2-sol": "gpt-6.2-sol", "gpt-6.2-astra": "gpt-6.2-astra",
            "claude-haiku-5-5": "Claude Haiku 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
            "claude-opus-5-5": "Claude Opus 5.5"}
    assert {m for m in METRICS if m.startswith("llm/")} == {f"llm/{k}" for k in llms}
    rows += [(name, f"llm/{k}") for k, name in llms.items()]
    out = ["| model | NLI-style theses | term theses |", "|---|---|---|"]
    for name, m in rows:
        out.append(f"| {name} | {num(m, 'checked-theses-acc')} | {num(m, 'checked-terms-acc')} |")
    return "\n".join(out)


def phil_card() -> str:
    meta = {"license": "mit", "language": ["en"], "library_name": "pytorch",
            "pipeline_tag": "text-classification", "base_model": GENERAL_ID,
            "datasets": [PHIL_ID, CORPUS_ID],
            "tags": ["natural-language-inference", "natural-logic", "cross-encoder", "philosophy"]}
    return front(meta) + f"""
# DeBERTa-v3-large for natural logic, philosophy finetune

The natural logic cross-encoder [{GENERAL_ID}](https://huggingface.co/{GENERAL_ID}),
finetuned on philosophical theses. It classifies the relation between two
philosophical positions (such as "God does not exist" and "the mind is identical to the
brain") into the seven relations of natural logic. From the paper {C.paper_link()}.
Code: {C.GITHUB}.

{RELATION_TABLE}

{USAGE.format(github=C.GITHUB, mid=PHIL_MODEL_ID, seed=C.DEFAULT_SEED)}
{FILES.format(seed=C.DEFAULT_SEED)}
## Training

Each seed starts from the general model of the same seed and is finetuned on the
training parts of [{PHIL_ID}](https://huggingface.co/datasets/{PHIL_ID}): theses in the
style of NLI data, generated by an LLM (gpt-6-luna), and short theses whose relation
turns on what technical terms mean, generated by gpt-6.1-sol. The relations are read
doxastically: one thesis entails another if accepting the first commits one to the
second by meaning and logic alone. A sample of the general corpus is replayed during
finetuning, so that the model keeps what it learned before. Same loss as the general
model, learning rate 5e-6 for the encoder and the heads, 3 epochs; the other settings
are the general model's.

## Results

Accuracy in % on the two hand-checked test sets of 140 pairs each (about 20 per
relation), from the paper. The NLI-style pairs come from the test split, whose areas of
philosophy the model never saw. The term theses were written by hand. The LLMs answer
with a prompt that explains the seven relations and the doxastic reading.

{phil_table()}

The NLI-style test pairs were generated by gpt-6-luna, the same LLM as the training
pairs, so the model learned its conventions. The term theses are the stricter test.

On the general test sets the finetune stays close to the general model:

{results_table("the general model (mean ± sd over 3 seeds)", "this model")}

## Limitations

- The training theses and their labels were generated by LLMs. Only the two test sets
  were checked by hand.
- The test sets are small.
- English only, and pairs longer than 96 tokens are truncated.

## License

The model is released under the MIT license. The philosophy data is CC BY 4.0; the
general corpus it replays is CC BY-NC-SA 4.0.

{citation_block()}"""


def counts(rel: str) -> list[dict]:
    with open(ROOT / "data" / rel) as f:
        return [json.loads(line) for line in f]


def corpus_card() -> str:
    splits = {s: counts(f"builds/corpus/{s}.jsonl") for s in ("train", "dev", "test")}
    meta = {"license": "cc-by-nc-sa-4.0", "language": ["en"],
            "task_categories": ["text-classification"],
            "task_ids": ["natural-language-inference"],
            "pretty_name": "Natural Logic Corpus", "size_categories": ["100K<n<1M"],
            "tags": ["natural-logic", "nli", "label-sets"]}
    configs = ("configs:\n- config_name: default\n  data_files:\n"
               + "".join(f"  - split: {s}\n    path: data/{s}.jsonl\n" for s in splits))
    head = front(meta, configs)
    # rows per source group and split
    groups = collections.defaultdict(collections.Counter)
    for s, rows in splits.items():
        for r in rows:
            groups[group_of(r["source"])][s] += 1
    src = ["| source | train | dev | test |", "|---|---|---|---|"]
    for g in GROUP_ORDER:
        if g in groups:
            src.append(f"| {g} | " + " | ".join(f"{groups[g][s]:,}" if groups[g][s] else "–"
                                                for s in splits) + " |")
    src.append("| total | " + " | ".join(f"{len(r):,}" for r in splits.values()) + " |")
    rel = ["| relation | train | dev | test |", "|---|---|---|---|"]
    for r in RELATIONS:
        rel.append(f"| {r} | " + " | ".join(f"{sum(x['relation'] == r for x in rows):,}"
                                           for rows in splits.values()) + " |")
    example = json.dumps(splits["train"][0], ensure_ascii=False)
    return head + f"""
# Natural Logic Corpus

A training corpus for the seven relations of MacCartney and Manning's natural logic,
built from existing three-way NLI and paraphrase datasets, pairs manufactured by logical
operations and a synthetic corpus with exactly computed labels. It is the corpus of the
paper {C.paper_link()}. The code that builds it, row for row, is at {C.GITHUB}; the
models trained on it are [{GENERAL_ID}](https://huggingface.co/{GENERAL_ID}) and
[{PHIL_MODEL_ID}](https://huggingface.co/{PHIL_MODEL_ID}).

{RELATION_TABLE}

## Label sets and LLM labels

A human NLI annotation does not fix one of the seven relations, only a set of them:

| human annotation | label set |
|---|---|
| entailment | {{equivalence, forward}} |
| contradiction | {{negation, alternation}} |
| neutral | {{reverse, cover, independence}} |
| SICK, neutral in both directions | {{cover, independence}} |
| MRPC paraphrase | {{equivalence, forward, reverse}} |

Every natural pair keeps this set, and an LLM (gpt-6-luna) decided which member holds.
The prompt reads both sentences as descriptions of one scene, counts settled facts and
literal meaning, and ignores plausibility and implicature. Sometimes the LLM's answer
lies outside the human set (it calls an NLI entailment independence, say). The file keeps
these rows with everything needed to decide what to do with them; the paper compares
three policies (below).

## Splits

| split | what it is |
|---|---|
| train | the training splits of every source, and generated pairs |
| dev | MNLI dev-matched, SICK TRIAL, PAWS-Wiki dev, generated dev pairs; dev and test pairs also appear swapped, (B, A) |
| test | MNLI dev-mismatched, SICK TEST, WANLI test, LingNLI dev, ANLI test (rounds 1–3), synthetic test; also swapped |

No development or test split of any source is in train, and SNLI pairs are not used
(only SNLI premises, as single sentences for the lexical generators).

Rows per source group:

{chr(10).join(src)}

Rows per label (the file's label, before any policy):

{chr(10).join(rel)}

## Fields

Every row of every split has every field.

| field | meaning |
|---|---|
| `a`, `b` | the ordered pair (A, B) |
| `relation` | the label |
| `relation_set` | the relations the annotation allows; `[relation]` when the label is definite |
| `forced` | the forced label, the default member of the human set (entailment → forward, contradiction → alternation, neutral → independence, paraphrase → equivalence) |
| `label_source` | who decided `relation`: `llm`, `human` (a one-relation human label, such as SICK's two directions), `forced` (the LLM's answer was outside the set or unsure) or `rule` (a generator) |
| `human` | the source's own verdict on the source's order (`entailment`, `paraphrase`, ...); null for generated rows |
| `human_set` | the relations the human verdict allows |
| `llm` | the LLM's answer, also when it is not the label; null if the pair was not annotated |
| `set_kind` | the kind of human set (`entail`, `contra`, `neutral`, `mrpc`); null for definite and rule rows |
| `llm_verdict` | `inside` (an answer inside the human set), `unsure`, or the outside answer |
| `base_label_source` | for a pair derived from a natural pair, the label source of that pair |
| `swapped` | the (B, A) copy of a dev or test pair; its labels are mapped through the converse |
| `source` | the source and subgroup, e.g. `mnli:fiction`, `manuf-neg/train/syntactic`; the part before `:` is the source group |
| `weight` | the training weight (0.5 for NLI pairs, which are annotated in one direction only) |

A pair derived from a natural pair (a negation distractor, a modifier cross row) maps
every label of its base through the operation, so it reads like any other row.

Example (train):

```json
{example}
```

## Label policies

The file stores every row. How a row is read is decided when it is loaded, by
`natural_logic.data.label_policy`. An answer inside the human set is the label, with the
human set as the label set. An answer outside the set is treated by the policy:

| policy | outside answer |
|---|---|
| replace | becomes the label, and the label set shrinks to it |
| crowd | the forced label with the human set |
| drop | the row is left out (the released models) |

On MRPC pairs an outside answer replaces the set under every policy, and an `unsure`
answer drops the row. A derived pair follows its base. The test sets are read as
*agree* (only pairs where crowd and LLM agree) or *all* (every pair with its crowd
verdict).

```python
from datasets import load_dataset
from natural_logic.data.label_policy import reading, resolve   # pip install git+{C.GITHUB}

ds = load_dataset("{CORPUS_ID}", split="train")
drop = reading("drop")
for row in ds:
    read = resolve(row, drop)          # None: left out; else (label, label set)
```

## Sources and license

| source | license |
|---|---|
| MNLI (Williams et al., 2018) | OANC license; parts of the fiction genre CC BY-SA 3.0 / CC BY 3.0 |
| WANLI (Liu et al., 2022) | CC BY 4.0 |
| LingNLI (Parrish et al., 2021) | as MNLI |
| ANLI (Nie et al., 2020) | CC BY-NC 4.0 |
| SICK (Marelli et al., 2014) | CC BY-NC-SA 3.0 |
| PAWS-Wiki (Zhang et al., 2019) | free use, acknowledging Google |
| MRPC (Dolan and Brockett, 2005) | Microsoft Research Data License |
| SNLI premises (Bowman et al., 2015) | CC BY-SA 4.0 |
| WordNet (lexical generators) | WordNet license |

Because of SICK and ANLI, the corpus is released under CC BY-NC-SA 4.0 (non-commercial,
share-alike). Please cite the original datasets as well. The LLM labels and the
generated pairs are ours.

{citation_block()}"""


GROUP_ORDER = ["MNLI", "WANLI", "LingNLI", "ANLI", "SICK", "MRPC", "PAWS-Wiki",
               "PAWS-Wiki argument swaps", "manufactured", "modifier insertion",
               "negation distractors", "synthetic"]


def group_of(source: str) -> str:
    g = source.split(":")[0]
    if g.startswith("mnli"):
        return "MNLI"
    if g.startswith("wanli"):
        return "WANLI"
    if g.startswith("lingnli"):
        return "LingNLI"
    if g.startswith("anli"):
        return "ANLI"
    if g == "sick":
        return "SICK"
    if g == "mrpc":
        return "MRPC"
    if g == "paws":
        return "PAWS-Wiki"
    if g == "paws-swap":
        return "PAWS-Wiki argument swaps"
    if g.startswith("manuf"):
        return "manufactured"
    if g.startswith("modif"):
        return "modifier insertion"
    if g.startswith("distract"):
        return "negation distractors"
    if g.startswith("synth"):
        return "synthetic"
    raise ValueError(f"unknown source group: {source}")


def phil_dataset_card() -> str:
    parts = {k: counts(v) for k, v in C.DATASETS["natural-logic-philosophy"].items()}
    meta = {"license": "cc-by-4.0", "language": ["en"],
            "task_categories": ["text-classification"],
            "task_ids": ["natural-language-inference"],
            "pretty_name": "Natural Logic Philosophy", "size_categories": ["10K<n<100K"],
            "tags": ["natural-logic", "philosophy", "synthetic"]}
    configs = ("configs:\n"
               "- config_name: theses\n  default: true\n  data_files:\n"
               + "".join(f"  - split: {s}\n    path: theses/{s}.jsonl\n" for s in ("train", "dev", "test"))
               + "- config_name: terms\n  data_files:\n  - split: train\n    path: terms/train.jsonl\n"
               "- config_name: checked\n  data_files:\n"
               "  - split: theses\n    path: checked/theses.jsonl\n"
               "  - split: terms\n    path: checked/terms.jsonl\n")
    head = front(meta, configs)
    n = {k: f"{len(v):,}" for k, v in parts.items()}
    rel = ["| relation | theses train | theses dev | theses test | terms train | checked theses | checked terms |",
           "|---|---|---|---|---|---|---|"]
    order = ["theses/train.jsonl", "theses/dev.jsonl", "theses/test.jsonl", "terms/train.jsonl",
             "checked/theses.jsonl", "checked/terms.jsonl"]
    for r in RELATIONS:
        rel.append(f"| {r} | " + " | ".join(str(sum(x["relation"] == r for x in parts[k]))
                                           for k in order) + " |")
    ex = {k: json.dumps(parts[k][0], ensure_ascii=False) for k in ("theses/train.jsonl", "checked/terms.jsonl")}
    return head + f"""
# Natural Logic Philosophy

Pairs of philosophical theses labelled with the seven relations of natural logic, from
the paper {C.paper_link()}. Philosophical theses are positions such as "God does not
exist" or "the mind is identical to the brain". The model finetuned on this data is
[{PHIL_MODEL_ID}](https://huggingface.co/{PHIL_MODEL_ID}); code: {C.GITHUB}.

{RELATION_TABLE}

The relations are read doxastically. A world is a complete and coherent philosophical
position, and one thesis entails another if accepting the first commits one to the
second by meaning and logic alone. (Many theses claim to be necessary truths, so a
metaphysical reading would collapse most labels.)

## Configs

| config | split | pairs | what it is |
|---|---|---|---|
| `theses` | train / dev / test | {n["theses/train.jsonl"]} / {n["theses/dev.jsonl"]} / {n["theses/test.jsonl"]} | theses in the style of NLI data, generated by gpt-6-luna |
| `terms` | train | {n["terms/train.jsonl"]} | short theses whose relation turns on technical terms, generated by gpt-6.1-sol |
| `checked` | theses / terms | {n["checked/theses.jsonl"]} / {n["checked/terms.jsonl"]} | the two hand-checked test sets of the paper |

**theses.** For each subarea of philosophy listed on PhilPapers, gpt-6-luna was asked
for two pairs of theses for each relation, together with the relation. Every sentence is
a view that someone defends and others deny. The splits are by topic group (the first
three levels of the PhilPapers category tree), so no area of philosophy is in two
splits, and training pairs that share a sentence with a dev or test pair were removed.

**terms.** Synonyms (haecceity and thisness), false synonyms (a priori and necessary),
narrower and broader terms in upward and downward monotone contexts, named positions
defined as each other's denial (theism and atheism), and named positions that merely
exclude each other (foundationalism and coherentism). Written by gpt-6.1-sol for the
areas of the theses' training split only. Training data only.

**checked.** 140 pairs each, about 20 per relation. `theses` are pairs picked at random
from the theses test split; a philosopher checked their labels, and pairs whose label
was wrong or ambiguous were left out (none was reworded or relabelled). `terms` were
written by hand and checked by a philosopher; none of them occurs in the training data,
but their terms do.

Pairs per relation:

{chr(10).join(rel)}

## Fields

| field | meaning |
|---|---|
| `a`, `b` | the ordered pair |
| `relation` | the label |
| `source` | `llm-phil:<model>/<effort>/<family>`, `llm-phil-terms:...`, or for the checked sets `hand-phil-...`; in theses dev / test, `llm-phil-hard` marks the pairs a bag-of-words model trained on the theses' training split gets wrong |
| `weight` | the training weight |
| `topic`, `group` | the PhilPapers category of the pair and its topic group (the first three levels), not in `checked` |
| `id` | the pair's id, `checked` only |

Examples:

```json
{ex["theses/train.jsonl"]}
{ex["checked/terms.jsonl"]}
```

## License

CC BY 4.0. The pairs were generated by LLMs (gpt-6-luna, gpt-6.1-sol) or written by
hand; the topics are PhilPapers category names.

{citation_block()}"""


def main():
    out = HERE / "cards"
    out.mkdir(exist_ok=True)
    cards = {"deberta-v3-large-natural-logic": general_card(),
             "deberta-v3-large-natural-logic-philosophy": phil_card(),
             "natural-logic-corpus": corpus_card(),
             "natural-logic-philosophy": phil_dataset_card()}
    assert set(cards) == set(C.MODELS) | set(C.DATASETS)
    for name, text in cards.items():
        (out / f"{name}.md").write_text(text)
        print(out / f"{name}.md")


if __name__ == "__main__":
    main()
