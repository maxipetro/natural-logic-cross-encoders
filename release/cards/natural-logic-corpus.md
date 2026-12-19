---
license: cc-by-nc-sa-4.0
language:
- en
task_categories:
- text-classification
task_ids:
- natural-language-inference
pretty_name: Natural Logic Corpus
size_categories:
- 100K<n<1M
tags:
- natural-logic
- nli
- label-sets
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: dev
    path: data/dev.jsonl
  - split: test
    path: data/test.jsonl
---

# Natural Logic Corpus

A training corpus for the seven relations of MacCartney and Manning's natural logic,
built from existing three-way NLI and paraphrase datasets, pairs manufactured by logical
operations and a synthetic corpus with exactly computed labels. It is the corpus of the
paper *Cross Encoders for Natural Logic: Data and Models*. The code that builds it, row for row, is at https://github.com/maxipetro/natural-logic-cross-encoders; the
models trained on it are [maxipetro/deberta-v3-large-natural-logic](https://huggingface.co/maxipetro/deberta-v3-large-natural-logic) and
[maxipetro/deberta-v3-large-natural-logic-philosophy](https://huggingface.co/maxipetro/deberta-v3-large-natural-logic-philosophy).

| index | relation | symbol | A and B ... |
|---|---|---|---|
| 0 | equivalence | ≡ | entail each other |
| 1 | forward | ⊏ | A entails B, but not conversely |
| 2 | reverse | ⊐ | B entails A, but not conversely |
| 3 | negation | ^ | exactly one of them is true |
| 4 | alternation | \| | cannot both be true, but can both be false |
| 5 | cover | ‿ | cannot both be false, but can both be true |
| 6 | independence | # | none of the above |

## Label sets and LLM labels

A human NLI annotation does not fix one of the seven relations, only a set of them:

| human annotation | label set |
|---|---|
| entailment | {equivalence, forward} |
| contradiction | {negation, alternation} |
| neutral | {reverse, cover, independence} |
| SICK, neutral in both directions | {cover, independence} |
| MRPC paraphrase | {equivalence, forward, reverse} |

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

| source | train | dev | test |
|---|---|---|---|
| MNLI | 391,991 | 5,766 | 17,992 |
| WANLI | 102,798 | – | 9,690 |
| LingNLI | 44,916 | – | 13,988 |
| ANLI | 162,698 | – | 4,852 |
| SICK | 4,388 | 990 | 9,776 |
| MRPC | 2,741 | – | – |
| PAWS-Wiki | 21,450 | 5,118 | – |
| PAWS-Wiki argument swaps | 3,727 | 828 | – |
| manufactured | 30,662 | 3,296 | – |
| modifier insertion | 47,916 | – | – |
| negation distractors | 42,807 | 6,546 | – |
| synthetic | 56,000 | 7,000 | 7,000 |
| total | 912,094 | 29,544 | 63,298 |

Rows per label (the file's label, before any policy):

| relation | train | dev | test |
|---|---|---|---|
| equivalence | 74,281 | 11,024 | 3,892 |
| forward | 241,233 | 2,682 | 9,555 |
| reverse | 31,569 | 2,682 | 9,555 |
| negation | 42,206 | 3,516 | 2,266 |
| alternation | 223,609 | 4,190 | 15,258 |
| cover | 17,271 | 1,282 | 1,062 |
| independence | 281,925 | 4,168 | 21,710 |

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
{"a": "I mean, there was the headset crowd, coordinating whatever it was they had to coordinate, the security crowd, with their hearing-aid like devices, and the cell-phone set, talking to--whom?", "b": "There were no headsets in the crowd.", "relation": "alternation", "relation_set": ["negation", "alternation"], "forced": "alternation", "label_source": "llm", "human": "contradiction", "human_set": ["negation", "alternation"], "llm": "alternation", "set_kind": "contra", "llm_verdict": "inside", "base_label_source": null, "swapped": false, "source": "mnli:slate", "weight": 0.5}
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
from natural_logic.data.label_policy import reading, resolve   # pip install git+https://github.com/maxipetro/natural-logic-cross-encoders

ds = load_dataset("maxipetro/natural-logic-corpus", split="train")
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

## Citation

```bibtex
@misc{petrowitsch2026crossencoders,
  title         = {Cross Encoders for Natural Logic: Data and Models},
  author        = {Petrowitsch, Maximilian and Bourget, David and Kapulkin, Chris},
  year          = {2026},
  note          = {arXiv preprint}
}
```
