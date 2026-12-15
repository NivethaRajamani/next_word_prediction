# Design explanation & video guide

## 1. What the brief asks for

Given a word, phrase or partial sentence, predict the most probable next word (with probability) and, iteratively,
a multi-word continuation - using a **recurrent** network (SimpleRNN / GRU / LSTM) with a **trainable embedding**,
that generalises to unseen phrasing and **degrades gracefully on out-of-vocabulary words**. Deliverables: a working
system, each evaluation criterion addressed, and a mandatory explanation video (approach, internals, dry run).

## 2. Requirement → where it lives

| Brief | Implementation |
|---|---|
| 4.1 raw text in, tokenise, vocabulary, integer sequences | `data_loader.clean_text`, `tokenizer.WordTokenizer`, `preprocessing` |
| 4.2 fixed-length sequences, trainable embedding (no one-hot) | `preprocessing.build_sequences` (length 20, pre-padded); `Embedding(vocab, 128, mask_zero=True)` in `model.py`; targets are integer ids with `sparse_categorical_crossentropy`, so no one-hot anywhere |
| 4.3 recurrent model + vanishing-gradient explanation | `model.py` builds SimpleRNN, LSTM and GRU; `train.py` compares them (see §4) |
| 4.4 next word + probability, iterative generation | `NextWordPredictor.predict_next`, `.generate`; `POST /predict` |
| 4.5 generalisation, OOV | train/val/test split by *article*; tokenizer fitted on train only; `<OOV>` handling (see §3) |
| 5 I/O: string in (+ optional word count), strings out | `PredictRequest` / `PredictResponse` |
| 6.1–6.2 accuracy, perplexity, convergence | `evaluate.py`; `metrics.json`, `history.json`, `training_curves.png` |
| 6.5 code quality | modular package, config dataclass, seeded runs, 33 tests |
| 7 video | §6 below + `python -m nwp.dry_run` |

## 3. Decisions that go beyond the notebook (and why)

1. **`<OOV>` was never trained in the notebook.** Its vocabulary was 26,346 words, below the 30,000 cap, so *no* training
   word was ever mapped to `<OOV>`; its embedding stayed at random initialisation. Unseen-word predictions worked only by luck.
   The pipeline now has `min_word_count` (default 2): words seen once in the training split become `<OOV>`, so the model
   learns what "an unknown word here" looks like. `--min-count 1` reproduces the notebook vocabulary.
2. **Greedy generation loops.** The notebook's outputs ("…the first time of the world twenty20 in the first time of the world")
   are a classic argmax cycle. `generate()` adds temperature, top-k, top-p and a repetition penalty; `temperature=0` is still available.
3. **`<OOV>` and padding are never suggested** as predictions (the notebook could return them; generation stopped on `<OOV>`).
4. **Gradient clipping** (`clipnorm=1.0`) added for the exploding side of the gradient problem.
5. **Tokenizer is JSON, not pickle**: portable, inspectable, no TensorFlow needed to tokenise, and index-identical to Keras
   (verified against a real `Tokenizer`).
6. **Cleaning**: also strips truncated tags such as `strong>TOKYO:` that the notebook's regex missed.
7. The notebook has a stray cell calling `model.fit` on an undefined `model` before the three models are built - drop it from the submission.

## 4. Architecture and the vanishing-gradient question

Pipeline: `ids (20) → Embedding(128) → {SimpleRNN | LSTM | GRU}(128) → Dropout(0.25) → Dense(vocab, softmax)`.

*Why plain RNNs struggle.* Backpropagation through time multiplies the gradient by the recurrent Jacobian at every step.
When its norm is below 1 the product shrinks exponentially with distance, so words 15 steps back barely influence learning
(vanishing); above 1 it blows up (exploding).

*How gated cells help.*
* **LSTM** keeps a separate **cell state** updated *additively*: `c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t`. The gradient along `c` is
  scaled only by the forget gate (≈1 when it chooses to remember), a near-constant "error carousel" instead of repeated squashing matrix products.
* **GRU** uses an update gate: `h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t`. When `z_t` is small, the state (and its gradient) passes
  through almost unchanged. The reset gate lets it drop irrelevant history. Fewer parameters than LSTM, similar behaviour.
* Gradient clipping handles the exploding case.

*Choice.* `train.py` trains all three on identical data and picks the lowest validation loss. In the notebook run **GRU won**
(test perplexity ≈ 855 vs 1,023 LSTM vs 1,053 SimpleRNN; top-1 12.3%, top-5 25.5%) - consistent with a small corpus where GRU's smaller
parameter count is an advantage. Re-run `python -m nwp.train` and quote `artifacts/metrics.json` for the numbers of your final model;
note that with `min_word_count=2` the vocabulary differs from the notebook's, so perplexities are not directly comparable between the two runs.

## 5. Honest evaluation notes (worth saying in the video)

* ~12% top-1 / ~25% top-5 is expected for word-level prediction over a few thousand news articles: a ~26k-word vocabulary and
  only ~10k training sentences (the notebook trains on 20% of them). `--sample-fraction 1.0` and more epochs are the first levers.
* Test targets that are `<OOV>` count toward the accuracy metrics (as in the notebook); they inflate it slightly.
* The corpus is sports/business news. Prompts like "Artificial intelligence is changing" are **out of domain**; the brief asks for
  *in-domain unseen* sequences, so demo with prompts like "The stock market closed", "The captain said the team" and keep one
  out-of-domain / OOV prompt to show graceful degradation.
* Output is lower-case and punctuation-free because the tokenizer is. There is no end-of-sentence token, so generation does not stop on its own.
* Overfitting check: `metrics.json` stores the train loss at the best epoch next to the validation loss; `training_curves.png` shows both.

## 6. Video outline (≈5–7 min)

1. **Approach (1 min)** - problem, why a recurrent model, why compare SimpleRNN/LSTM/GRU, corpus choice (news CSV, 2 categories) and its preparation.
2. **How it works (2–3 min)** - walk the layout in the README: cleaning → article-level split (no leakage) → sentences → tokenizer on train only →
   prefix pairs `(w1)→w2, (w1 w2)→w3 …` → embedding → GRU → softmax → loss/metrics → API. Show `training_curves.png` and the comparison in `metrics.json`;
   explain the vanishing-gradient answer from §4; disclose libraries (TensorFlow/Keras, NumPy, Pandas, scikit-learn, NLTK, Matplotlib, FastAPI).
3. **Dry run (2 min)** - `python -m nwp.dry_run "The government has announced"`: raw text → tokens → ids → padded vector → embedding shape → hidden state →
   softmax top-5 → three generation steps feeding back. Repeat with an unseen word to show `<OOV>`.
4. **Live demo (1 min)** - UI at `/`: click candidate chips, then *Generate*; show an unseen word and the warning.
