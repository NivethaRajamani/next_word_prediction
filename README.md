# Next Word Prediction

A word-level recurrent language model (Embedding → SimpleRNN / LSTM / GRU → softmax) that predicts the
most probable next word, generates continuations, and is served through a **FastAPI** service with a small web UI.

```
raw CSV ─► clean ─► article-level split ─► sentences ─► tokenizer (train only) ─► prefix sequences
                                                                                        │
UI / curl ─► FastAPI ─► NextWordPredictor ◄── model.keras + tokenizer.json ◄── train & compare RNN/LSTM/GRU
```

## Project layout

```
nwp/                    core package (no web code)
  config.py             every hyper-parameter in one dataclass
  data_loader.py        load CSV, clean HTML/whitespace, de-duplicate, article-level split
  preprocessing.py      sentence splitting (NLTK, regex fallback), padding, (prefix -> next word) pairs
  tokenizer.py          JSON-serialisable tokenizer, index-compatible with Keras' Tokenizer
  model.py              Embedding -> RNN|LSTM|GRU -> Dropout -> Dense(softmax)
  train.py              trains + compares architectures, saves the best + metrics + curves
  evaluate.py           loss, top-1/3/5 accuracy, perplexity (also a CLI to re-score saved artifacts)
  predictor.py          predict_next() and generate() (greedy or temperature/top-k/top-p sampling)
  predict.py            command-line predictor
  dry_run.py            step-by-step pipeline walkthrough for the explanation video
  import_notebook.py    import the model + tokenizer.pkl saved by the original Colab notebook
api/                    FastAPI app (main.py, schemas.py) + static/index.html UI
tests/                  33 tests incl. a real end-to-end train -> save -> load -> serve run
docs/EXPLANATION.md     design rationale, criteria mapping, video script
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### A) Use the model you already trained in the notebook

```bash
python -m nwp.import_notebook --model next_word_prediction_model.keras --tokenizer tokenizer.pkl --model-type GRU
```
This converts `tokenizer.pkl` to `artifacts/tokenizer.json` (identical word indices) and registers the model.
Only unpickle a file you created yourself.

### B) Train from scratch with the modular pipeline

```bash
# put the news CSV (columns: Article, NewsType) at data/raw/news.csv, or pass --data
python -m nwp.train --data data/raw/news.csv                       # notebook-style: 20% of sentences, 3 architectures
python -m nwp.train --data data/raw/news.csv --models GRU --epochs 15 --sample-fraction 1.0
python -m nwp.evaluate --data data/raw/news.csv                    # re-score on the held-out test split
```
Outputs land in `artifacts/`: `model.keras`, `tokenizer.json`, `config.json`, `metrics.json`,
`history.json`, `training_curves.png`.

### Run the API + UI

```bash
uvicorn api.main:app --reload          # UI: http://127.0.0.1:8000   docs: http://127.0.0.1:8000/docs
```
Set `NWP_ARTIFACT_DIR` to serve a different artifacts folder.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `{"text": "...", "top_k": 5, "num_words": 0}` → predicted word, probability, ranked candidates; with `num_words > 0` also `generated_text` / `full_text` |
| `GET /model-info` | architecture, vocabulary size, context length, parameter count |
| `GET /health` | `ok` / `degraded` (model missing) |

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"text": "The government has", "top_k": 3, "num_words": 10, "seed": 7}'
```

### CLI and dry run

```bash
python -m nwp.predict "the government has announced" --generate 15
python -m nwp.dry_run "The government has announced"      # 8-step walkthrough for the video
```

### Tests

```bash
pytest -q
```

## Design notes

* **Context window** is 20 words, left-padded; padding is masked inside the RNN (`mask_zero=True`).
* **Reported probability** is the raw softmax value; `<OOV>` and padding are never *suggested* as a next word.
* **Unseen words** map to `<OOV>`; the response lists them in `oov_tokens` + `warnings` and still predicts from the rest of the context.
* **Generation** defaults to temperature 0.8 + top-k 40 + top-p 0.9 + repetition penalty; `temperature=0` gives greedy decoding.
* On GPU, left-padding + masking disables cuDNN's fused kernel (still works, just slower). CPU is unaffected.
* The model is lower-cased and punctuation-free by design, so outputs are plain lower-case words.
