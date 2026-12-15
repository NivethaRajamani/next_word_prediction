"""Step-by-step walkthrough of one input through the whole pipeline.

Made for the assessment's explanation video (requirement 7c):

    python -m nwp.dry_run "The government has announced"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import Config, OOV_ID, PAD_ID
from .predictor import NextWordPredictor
from .preprocessing import pad_pre


def _h(n: int, title: str) -> None:
    print(f"\n{'=' * 78}\nSTEP {n}: {title}\n{'=' * 78}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", nargs="?", default="The government has announced")
    p.add_argument("--artifact-dir", type=Path, default=Config.artifact_dir)
    p.add_argument("--steps", type=int, default=3, help="generation steps to show")
    a = p.parse_args()

    pr = NextWordPredictor.from_artifacts(a.artifact_dir)
    tok, model, L = pr.tokenizer, pr.model, pr.max_seq_len
    emb_layer, rnn_layer = model.layers[0], model.layers[1]

    _h(1, "Raw input")
    print(repr(a.text))

    _h(2, "Pre-processing + tokenisation (lower-case, strip punctuation, split)")
    words = tok.tokenize(a.text)
    print(words)

    _h(3, "Vocabulary lookup: word -> integer id   (1 = <OOV>, 0 = padding)")
    ids = [tok.word_to_id(w) for w in words]
    for w, i in zip(words, ids):
        print(f"  {w:<18} -> {i:<6}{'   <-- unseen word, mapped to <OOV>' if i == OOV_ID else ''}")

    _h(4, f"Fixed-length sequence (length {L}, left-pad / left-truncate)")
    padded = pad_pre(ids or [OOV_ID], L)
    print(padded)
    print(f"  {padded.count(PAD_ID)} padding zeros are masked out by the embedding layer")

    x = np.asarray([padded], dtype=np.int32)
    mask = emb_layer.compute_mask(x)

    _h(5, "Trainable embedding layer: id -> dense vector")
    emb = emb_layer(x)
    print(f"  shape {tuple(x.shape)} -> {tuple(emb.shape)}  (batch, time, embedding_dim)")
    print(f"  vector of last word '{words[-1] if words else '<OOV>'}': first 6 dims = "
          f"{[round(float(v), 3) for v in np.asarray(emb[0, -1, :6])]}")

    _h(6, f"{pr.meta.get('model_type', 'RNN')} layer: reads the sequence left->right")
    h = rnn_layer(emb, mask=mask)
    print(f"  final hidden state shape {tuple(h.shape)} - a summary of the whole context")
    print(f"  first 6 values = {[round(float(v), 3) for v in np.asarray(h[0, :6])]}")

    _h(7, "Dense + softmax: probability for every vocabulary word")
    result = pr.predict_next(a.text, top_k=5)
    print(f"  output size = {pr.vocab_size} probabilities")
    for r in result.predictions:
        print(f"  {r['word']:<15} {r['probability']:.4f}  {'#' * int(r['probability'] * 100)}")
    print(f"\n  => predicted next word: '{result.next_word}'")
    for w in result.warnings:
        print(f"  note: {w}")

    _h(8, "Iterative generation: feed each prediction back in as input")
    context = a.text
    gen = pr.generate(a.text, a.steps, seed=1)
    for i, w in enumerate(gen, 1):
        print(f"  step {i}: input='{context}'  ->  '{w}'")
        context += " " + w
    print(f"\n  final: {context}")


if __name__ == "__main__":
    main()
