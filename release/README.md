# The Hugging Face release

Two models and two datasets (names in `common.py`):

| repository | from |
|---|---|
| `maxipetro/deberta-v3-large-natural-logic` | `runs/dual-head/set0.3/drop/s{13,42,7}` |
| `maxipetro/deberta-v3-large-natural-logic-philosophy` | `runs/philosophy/dual-head/s{13,42,7}` |
| `maxipetro/natural-logic-corpus` (dataset) | `data/builds/corpus/{train,dev,test}.jsonl` |
| `maxipetro/natural-logic-philosophy` (dataset) | `data/builds/{philosophy,terms}/`, `data/checked/` |

A model holds seed 13 at its top level and every seed in `seed<N>/`: `model.safetensors`
(the run's `model.pt`, checked tensor by tensor), `config.json` (the run's, plus run id,
seed and the encoder's config, so that loading needs no pretrained encoder) and the
tokenizer. `natural_logic.classify.Classifier("maxipetro/<model>[/seed42]")` loads it.

## Steps

```bash
python release/cards.py                       # cards from results/metrics.json and data/ (any machine)

# where the runs are (Narval: source slurm/env.sh first)
salloc --time=1:00:00 --mem=16G --cpus-per-task=2   # the export needs no internet
python release/export.py $NL/release           # ~10 GB of models + 600 MB of data
exit

# login node (internet)
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
hf auth login                                  # a write token; stored under $HF_HOME
python release/upload.py upload $NL/release    # every repository private
python release/upload.py status
python release/upload.py check                 # every model and seed from the hub
python release/upload.py publish               # when the GitHub repository goes public
```

Once the paper has its arXiv id: set `ARXIV` in `common.py`, run `cards.py` and
`upload.py cards`. The same after any other change to a card.
