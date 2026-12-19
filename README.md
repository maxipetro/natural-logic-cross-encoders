# Cross-Encoders for Natural Logic

Code, data and experiments of the paper *Cross Encoders for Natural Logic: Data and
Models*. A cross-encoder (DeBERTa-v3-large) classifies an ordered sentence pair
(A, B) into the seven relations of MacCartney and Manning's natural logic.

## Models and data

| on Hugging Face | what it is | license |
|---|---|---|
| [maxipetro/deberta-v3-large-natural-logic](https://huggingface.co/maxipetro/deberta-v3-large-natural-logic) | the released model: dual head, Set+LLM 0.3, drop (3 seeds) | MIT |
| [maxipetro/deberta-v3-large-natural-logic-philosophy](https://huggingface.co/maxipetro/deberta-v3-large-natural-logic-philosophy) | its finetune on philosophical theses (3 seeds) | MIT |
| [maxipetro/natural-logic-corpus](https://huggingface.co/datasets/maxipetro/natural-logic-corpus) | the seven-way corpus (train / dev / test) | CC BY-NC-SA 4.0 |
| [maxipetro/natural-logic-philosophy](https://huggingface.co/datasets/maxipetro/natural-logic-philosophy) | the philosophy corpus and the two hand-checked test sets | CC BY 4.0 |

```bash
pip install git+https://github.com/maxipetro/natural-logic-cross-encoders
```

```python
from natural_logic.classify import Classifier
clf = Classifier("maxipetro/deberta-v3-large-natural-logic")   # "…/seed42" for seed 42
clf(["A man is sitting."], ["A man is not sitting."])
# [{"relation": "negation", "probabilities": {"equivalence": ..., ...}}]
```

The data steps below rebuild both corpora from the raw datasets, row for row. The code
is Apache 2.0.

| index | relation | A and B ... | primitives (fwd, rev, exc, exh) |
|---|---|---|---|
| 0 | equivalence | entail each other | 1 1 0 0 |
| 1 | forward | A entails B, not conversely | 1 0 0 0 |
| 2 | reverse | B entails A, not conversely | 0 1 0 0 |
| 3 | negation | exactly one is true | 0 0 1 1 |
| 4 | alternation | cannot both be true, can both be false | 0 0 1 0 |
| 5 | cover | cannot both be false, can both be true | 0 0 0 1 |
| 6 | independence | none of the above | 0 0 0 0 |

## Layout

```
natural_logic/
  relations.py        the seven relations, their primitives and converse
  paths.py            where every input and output lives
  jsonl.py            reading and writing JSONL (plain or gzipped)
  experiments.py      THE experiment list: every run of the paper, and the data steps

  data/               the corpus
    download.py         raw corpora, benchmarks and checkpoints (checked by MD5)
    text.py             text repair and normalisation
    natural.py          raw corpora -> natural pairs with label sets; + the LLM's answers
    label_policy.py     how a row is read: replace / crowd / drop (training), agree / all / union (test)
    pair.py             a pair while it is built; the labels of derived pairs
    lexicon.py          the WordNet lexicon of the generators
    sentences.py        word swaps and negation of single sentences
    manufacture.py      manufactured pairs (negations, lexical swaps)
    modifiers.py        modifier and quantifier insertion, labels composed with the join
    distractors.py      negation distractors of natural pairs
    paws.py             PAWS-Wiki paraphrases and argument swaps
    build.py            all of the above -> the natural build (train / dev / test)
    synthetic.py        the template corpus with exactly computed labels
    philosophy.py       the philosophy corpus, split by topic; the term theses
    mix.py              natural + synthetic = corpus; philosophy + terms + replay

  llm/                everything an LLM made (the outputs are shipped in data/llm/)
    client.py           OpenAI / Anthropic requests; --dump-requests writes them without calling
    annotate.py         the seven-way annotation of the natural pairs (gpt-6-luna)
    philosophy.py       generation of the philosophical theses and the term theses
    judge.py            the LLMs on the two hand-checked philosophy test sets

  model/
    architectures.py    encoder + heads: single head, primitive-only, dual head, ...
    losses.py           cross-entropy, set loss (+ lambda), primitive loss
    inputs.py           examples, batches, the balanced sampler
  train.py            one run of the paper, or a model on your own data
  classify.py         classify sentence pairs with a trained model
  evaluate/
    testsets.py         every test set -> data/tests/
    predict.py          one run (or a reference model) on every test set, both orders
    metrics.py          F1, set accuracy, three-way accuracy, calibration
  report.py           every number of the paper -> results/numbers.tex

release/              the Hugging Face release: cards, export (model.pt -> safetensors), upload

prompts/              the LLM prompts, exactly as used
data/
  wordnet_lexicon.json  the WordNet extraction (natural_logic.data.lexicon build-cache)
  llm/annotation/       the LLM's answers on the natural pairs, per pool
  llm/philosophy/       the philosophy corpora, their topic files and the raw term runs
  llm/judges/           the LLMs' answers on the hand-checked sets
  checked/              the two hand-checked philosophy test sets (140 pairs each)
  raw/, natural/, builds/, tests/   downloaded or made by the pipeline (not in git)
tests/
```

## Training on your own data

Training and dev files have one pair per line. A row needs `a`, `b` and `relation` (one
of the seven names above); it may add `relation_set`, the relations its annotation
allows, if the annotation cannot tell them apart (`relation` is then the member you
believe holds, and it must be in the set).

```json
{"a": "A man is sitting.", "b": "A man is not sitting.", "relation": "negation"}
{"a": "A dog runs.", "b": "An animal runs.", "relation": "forward", "relation_set": ["equivalence", "forward"]}
```

```bash
python -m natural_logic.train --train train.jsonl --dev dev.jsonl --out runs/mine \
    [--arch dual-head] [--label-weight 0.3] [--hard-labels] [--init-from runs/other]
python -m natural_logic.classify runs/mine pairs.jsonl > predictions.jsonl   # or a hub model
```

Rows with a `relation_set` are trained with the set loss plus `--label-weight` times
the cross-entropy on `relation` (`--hard-labels` uses `relation` alone). Everything else
is the paper's setup (below). `--init-from` continues from a trained model of the same
architecture (a run directory or a hub model such as
`maxipetro/deberta-v3-large-natural-logic`), as the philosophy finetune does. From Python:

```python
from natural_logic.classify import Classifier
clf = Classifier("runs/mine")
clf(["A man is sitting."], ["A man is not sitting."])
# [{"relation": "negation", "probabilities": {"equivalence": 0.01, ...}}]
```

The pretrained encoder is read from `pretrained/deberta-v3-large` if it is there, else
downloaded from the Hugging Face hub.

## Reproducing the paper

Every step is a module with a command line; nothing here submits jobs, so wrap the
commands in your own scheduler scripts. Steps marked GPU need one.

```bash
pip install -e .                               # Python >= 3.11
python -m natural_logic.data.download                 # internet: raw data, benchmarks, checkpoints

python -m natural_logic.data.natural collect          # -> data/natural/pairs.jsonl (751,237 pairs)
python -m natural_logic.data.natural merge            # + data/llm/annotation -> annotated.jsonl
python -m natural_logic.data.build                    # -> data/builds/natural (about 10 min)
python -m natural_logic.data.synthetic                # -> data/builds/synthetic (about 10 min)
python -m natural_logic.data.mix corpus               # -> data/builds/corpus
python -m natural_logic.data.philosophy               # -> data/builds/philosophy, data/builds/terms
python -m natural_logic.data.mix philosophy-replay    # -> data/builds/philosophy-replay
python -m natural_logic.evaluate.testsets             # -> data/tests

python -m natural_logic.experiments                   # every run id
python -m natural_logic.train <run id>                # GPU, one run
python -m natural_logic.evaluate.predict <run id>     # GPU, every test set
python -m natural_logic.evaluate.predict --references # GPU, the two three-way reference models
python -m natural_logic.report                        # -> results/metrics.json, results/numbers.tex
```

The philosophy runs (`philosophy/dual-head/s<seed>`) start from the released model of
the same seed (`dual-head/set0.3/drop/s<seed>`), so they come after it.

The data steps are deterministic: they reproduce the corpus the paper's runs trained
on, row for row. The LLM steps (`natural_logic.llm.*`) are not rerun; their outputs are
shipped, and `--dump-requests FILE` writes the exact request bodies of a run without
any API call. The paper reads its numbers from `results/numbers.tex`
(`\nlpm{dual-head/set0.3/drop/sick7-f1}`, keys listed in `natural_logic/report.py`).

## The setup in short

- **Corpus.** The natural pairs of MNLI, WANLI, LingNLI, ANLI, SICK (train) and MRPC
  keep the set of relations their human annotation allows, and an LLM decides which
  member holds; PAWS paraphrases and argument swaps; pairs manufactured from single
  sentences (negations, lexical swaps, modifier insertion, negation distractors); and
  a synthetic corpus of template pairs. Dev: MNLI dev-matched, SICK TRIAL, PAWS dev,
  generated dev pairs. Test: MNLI dev-mismatched, SICK TEST, WANLI test, LingNLI dev,
  ANLI test, synthetic test. No dev or test split of any source is trained on.
- **Label treatments** (training): Forced (the forced label), LLM (the LLM label),
  Set_lambda (set loss + lambda x cross-entropy on the LLM label). **Policies** for an
  LLM answer outside the human set: replace, crowd, drop.
- **Training.** AdamW, learning rate 1e-5 (heads x3), batch 64, 3 epochs, 10% warm-up,
  96 tokens, classes sampled uniformly, every pair swapped to its converse with
  probability 1/2; the checkpoint is the best epoch on dev read like train.

## Citation

```bibtex
@misc{petrowitsch2026crossencoders,
  title         = {Cross Encoders for Natural Logic: Data and Models},
  author        = {Petrowitsch, Maximilian and Bourget, David and Kapulkin, Chris},
  year          = {2026},
  note          = {arXiv preprint}
}
```
