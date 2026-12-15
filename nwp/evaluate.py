"""Metrics: loss, top-k accuracy, perplexity - plus a standalone CLI that re-scores saved artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import Config
from .utils import get_logger

log = get_logger("evaluate")


def evaluate_model(model, X, y, batch_size: int = 256) -> dict:
    res = model.evaluate(X, y, batch_size=batch_size, verbose=0, return_dict=True)
    return {
        "loss": float(res["loss"]),
        "perplexity": float(np.exp(res["loss"])),
        "top_1_accuracy": float(res["sparse_categorical_accuracy"]),
        "top_3_accuracy": float(res["top_3_accuracy"]),
        "top_5_accuracy": float(res["top_5_accuracy"]),
    }


def main() -> None:
    """Re-score the saved model on the held-out test split (same seed => same split)."""
    import keras

    from .data_loader import load_dataset, prepare_dataframe, split_articles
    from .preprocessing import build_sequences, split_sentences
    from .tokenizer import WordTokenizer

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--data", type=Path, default=Config.data_path)
    p.add_argument("--artifact-dir", type=Path, default=Config.artifact_dir)
    p.add_argument("--text-column", default=Config.text_column)
    p.add_argument("--label-column", default=Config.label_column)
    a = p.parse_args()

    meta = json.loads((a.artifact_dir / "config.json").read_text())
    cfg = Config(data_path=a.data, text_column=a.text_column, label_column=a.label_column,
                 artifact_dir=a.artifact_dir, max_seq_len=meta["max_seq_len"],
                 seed=meta.get("seed", Config.seed))
    tok = WordTokenizer.load(a.artifact_dir / "tokenizer.json")
    model = keras.models.load_model(a.artifact_dir / "model.keras")

    df = prepare_dataframe(load_dataset(cfg.data_path), cfg)
    _, _, test_df = split_articles(df, cfg)
    X, y = build_sequences(split_sentences(test_df["clean_text"]), tok, cfg.max_seq_len)
    metrics = evaluate_model(model, X, y)
    log.info("Test (%d examples): %s", len(y), json.dumps(metrics, indent=2))
    (a.artifact_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
