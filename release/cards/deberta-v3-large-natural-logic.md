---
license: mit
language:
- en
library_name: pytorch
pipeline_tag: text-classification
base_model: microsoft/deberta-v3-large
datasets:
- maxipetro/natural-logic-corpus
tags:
- natural-language-inference
- natural-logic
- cross-encoder
- deberta-v3
---

# DeBERTa-v3-large for natural logic

A cross-encoder that classifies an ordered sentence pair (A, B) into the seven relations
of MacCartney and Manning's natural logic, instead of the three labels of natural
language inference (entailment, contradiction, neutral). It tells equivalence from
entailment, and the denial of a sentence (negation) from a merely incompatible sentence
(alternation). It is the model released with the paper *Cross Encoders for Natural Logic: Data and Models*. Code, corpus
and every experiment: https://github.com/maxipetro/natural-logic-cross-encoders.

| index | relation | symbol | A and B ... |
|---|---|---|---|
| 0 | equivalence | ≡ | entail each other |
| 1 | forward | ⊏ | A entails B, but not conversely |
| 2 | reverse | ⊐ | B entails A, but not conversely |
| 3 | negation | ^ | exactly one of them is true |
| 4 | alternation | \| | cannot both be true, but can both be false |
| 5 | cover | ‿ | cannot both be false, but can both be true |
| 6 | independence | # | none of the above |

## Usage

The model has its own heads on top of the encoder, so it is loaded with the paper's code,
not with `transformers` alone.

```bash
pip install git+https://github.com/maxipetro/natural-logic-cross-encoders
```

```python
from natural_logic.classify import Classifier

clf = Classifier("maxipetro/deberta-v3-large-natural-logic")          # seed 13; "maxipetro/deberta-v3-large-natural-logic/seed42" is seed 42
clf(["A man is sitting.", "A dog runs."], ["A man is not sitting.", "An animal runs."])
# [{"relation": "...", "probabilities": {"equivalence": ..., "forward": ..., ...}}, ...]
```

From the command line, with one pair per line (`{"a": ..., "b": ...}`):

```bash
python -m natural_logic.classify maxipetro/deberta-v3-large-natural-logic pairs.jsonl > predictions.jsonl
```

The order of the sentences matters. By default the classifier averages both orders,
p(r | A, B) and p(converse of r | B, A), so that (A, B) and (B, A) always get converse
relations (forward and reverse swap, the others stay). `Classifier(..., both_orders=False)`
or `--one-order` uses (A, B) alone. Pairs are truncated to 96 tokens, as in training.

To finetune the model on your own data (rows `a`, `b`, `relation`, optionally
`relation_set`):

```bash
python -m natural_logic.train --train train.jsonl --dev dev.jsonl --out runs/mine \
    --arch dual-head --init-from maxipetro/deberta-v3-large-natural-logic
```

## Files

The top level holds seed 13. Every seed of the paper is also in its own folder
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

## Training

The model was trained on the seven-way corpus [maxipetro/natural-logic-corpus](https://huggingface.co/datasets/maxipetro/natural-logic-corpus)
(MNLI, WANLI, LingNLI, ANLI, SICK, MRPC and PAWS-Wiki pairs, manufactured pairs and a
synthetic corpus). The human annotation of an NLI pair only fixes a set of relations
(an entailment is an equivalence or a forward entailment), and an LLM (gpt-6-luna)
decided which member holds. Pairs where the LLM's answer lies outside the human set
were left out (the policy *drop*), except MRPC pairs, which take the LLM's answer.

The loss on a pair with a label set S and an LLM label y is the set loss
−log Σ_{r∈S} p(r) plus 0.3 times the cross-entropy on y (Set+LLM 0.3 in the paper).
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
correct if it lies in the gold label's class ({≡, ⊏} for entailment, {^, |} for
contradiction, the rest for neutral). FraCaS, MED and SICCK are benchmarks of logical
inference. SICK-7 is the seven-way accuracy on the SICK test pairs whose two annotated
directions fix the relation. The reference models are three-way models of the same
size.

| model | MNLI-mm | ANLI | WANLI | LingNLI | FraCaS (1 premise) | FraCaS (all) | SICK-7 | MED | SICCK |
|---|---|---|---|---|---|---|---|---|---|
| this model (mean ± sd over 3 seeds) | 86.8 ± 0.1 | 65.1 ± 0.2 | 75.6 ± 0.1 | 81.8 ± 0.3 | 78.0 ± 1.1 | 74.9 ± 0.6 | 86.2 ± 0.3 | 75.8 ± 1.9 | 69.6 ± 0.5 |
| its philosophy finetune | 85.2 ± 0.1 | 63.8 ± 0.4 | 74.8 ± 0.2 | 80.1 ± 0.2 | 77.0 ± 0.0 | 76.4 ± 0.9 | 86.6 ± 0.3 | 74.9 ± 1.0 | 70.1 ± 1.0 |
| cross-encoder/nli-deberta-v3-large | 90.4 | 42.8 | 65.5 | 84.6 | 67.2 | 62.9 | 49.5 | 47.4 | 54.5 |
| MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | 90.7 | 67.9 | 77.0 | 88.1 | 74.9 | 73.7 | 55.1 | 55.8 | 58.2 |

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

## Citation

```bibtex
@misc{petrowitsch2026crossencoders,
  title         = {Cross Encoders for Natural Logic: Data and Models},
  author        = {Petrowitsch, Maximilian and Bourget, David and Kapulkin, Chris},
  year          = {2026},
  note          = {arXiv preprint}
}
```
