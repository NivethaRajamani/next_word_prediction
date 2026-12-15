"""Training pipeline: data -> tokenizer -> sequences -> train/compare architectures -> save best.

    python -m nwp.train --data data/raw/news.csv
    python -m nwp.train --data data/raw/news.csv --models GRU --epochs 15 --sample-fraction 1.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import Config
from .data_loader import load_dataset, prepare_dataframe, split_articles
from .evaluate import evaluate_model
from .model import MODEL_TYPES, build_model
from .preprocessing import build_sequences, sample_sentences, split_sentences
from .tokenizer import WordTokenizer
from .utils import get_logger, set_seed

log = get_logger("train")


def _callbacks(ckpt_path: Path, cfg: Config):
    import keras

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.early_stopping_patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
    ]


def _plot_histories(histories: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        line, = axes[0].plot(h["val_loss"], marker="o", label=f"{name} val")
        axes[0].plot(h["loss"], linestyle="--", color=line.get_color(), alpha=0.6, label=f"{name} train")
        axes[1].plot(h["val_sparse_categorical_accuracy"], marker="o", label=name)
    axes[0].set(title="Loss (solid=validation, dashed=train)", xlabel="epoch", ylabel="loss")
    axes[1].set(title="Validation top-1 accuracy", xlabel="epoch", ylabel="accuracy")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=130)
    plt.close(fig)


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    out = cfg.artifact_dir
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    # 1) data
    df = prepare_dataframe(load_dataset(cfg.data_path), cfg)
    train_df, val_df, test_df = split_articles(df, cfg)

    # 2) sentences
    train_s = split_sentences(train_df["clean_text"])
    val_s = split_sentences(val_df["clean_text"])
    test_s = split_sentences(test_df["clean_text"])
    log.info("Sentences -> train %d | val %d | test %d", len(train_s), len(val_s), len(test_s))

    # 3) tokenizer - fitted on TRAIN ONLY so val/test genuinely contain unseen words
    tok = WordTokenizer(cfg.max_vocab_size, cfg.min_word_count).fit(train_s)
    vocab_size = tok.vocab_size
    log.info("Vocabulary size: %d (min_count=%d)", vocab_size, cfg.min_word_count)

    # 4) supervised sequences
    X_tr, y_tr = build_sequences(sample_sentences(train_s, cfg.train_sample_fraction, cfg.seed), tok, cfg.max_seq_len)
    X_va, y_va = build_sequences(sample_sentences(val_s, cfg.val_sample_fraction, cfg.seed), tok, cfg.max_seq_len)
    X_te, y_te = build_sequences(test_s, tok, cfg.max_seq_len)
    log.info("Examples -> train %s | val %s | test %s", X_tr.shape, X_va.shape, X_te.shape)
    oov_rate = float(np.mean(y_te == 1))
    log.info("Share of test targets that are <OOV>: %.1f%%", 100 * oov_rate)

    # 5) train every candidate architecture, compare on validation loss
    results, histories, models = {}, {}, {}
    for name in cfg.model_types:
        log.info("=== Training %s ===", name)
        model = build_model(name, vocab_size, cfg)
        hist = model.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            callbacks=_callbacks(out / "checkpoints" / f"{name}_best.keras", cfg),
            verbose=2,
        )
        histories[name] = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
        test_metrics = evaluate_model(model, X_te, y_te)
        best_epoch = int(np.argmin(hist.history["val_loss"]))
        results[name] = {
            "params": int(model.count_params()),
            "epochs_run": len(hist.history["loss"]),
            "best_epoch": best_epoch + 1,
            "best_val_loss": float(min(hist.history["val_loss"])),
            "train_loss_at_best": float(hist.history["loss"][best_epoch]),
            "test": test_metrics,
        }
        models[name] = model
        log.info("%s test: %s", name, json.dumps(test_metrics))

    best = min(results, key=lambda n: results[n]["best_val_loss"])
    log.info("Best architecture by validation loss: %s", best)

    # 6) persist artifacts
    (out / "models").mkdir(exist_ok=True)
    for name, m in models.items():  # every candidate is kept so the UI/API can switch between them
        m.save(out / "models" / f"{name}.keras")
    models[best].save(out / "model.keras")  # default = best by validation loss
    tok.save(out / "tokenizer.json")
    meta = {
        "model_type": best,
        "available_models": list(models),
        "max_seq_len": cfg.max_seq_len,
        "vocab_size": vocab_size,
        "embedding_dim": cfg.embedding_dim,
        "rnn_units": cfg.rnn_units,
        "seed": cfg.seed,
        "min_word_count": cfg.min_word_count,
        "source": "trained by nwp.train",
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    (out / "metrics.json").write_text(json.dumps({"best_model": best, "results": results}, indent=2))
    (out / "history.json").write_text(json.dumps(histories, indent=2))
    _plot_histories(histories, out)
    log.info("Artifacts written to %s", out.resolve())
    return {"best": best, "results": results}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    p.add_argument("--data", type=Path, default=d.data_path)
    p.add_argument("--text-column", default=d.text_column)
    p.add_argument("--label-column", default=d.label_column, help="column used to stratify the split")
    p.add_argument("--artifact-dir", type=Path, default=d.artifact_dir)
    p.add_argument("--models", nargs="+", default=list(d.model_types), choices=MODEL_TYPES)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    p.add_argument("--min-count", type=int, default=d.min_word_count,
                   help="words rarer than this become <OOV> (1 = notebook behaviour)")
    p.add_argument("--sample-fraction", type=float, default=d.train_sample_fraction,
                   help="fraction of train/val sentences used (1.0 = everything)")
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args(argv)
    return Config(
        data_path=a.data, text_column=a.text_column, label_column=a.label_column or None,
        artifact_dir=a.artifact_dir, model_types=tuple(a.models), epochs=a.epochs,
        batch_size=a.batch_size, max_seq_len=a.max_seq_len, min_word_count=a.min_count,
        train_sample_fraction=a.sample_fraction, val_sample_fraction=a.sample_fraction, seed=a.seed,
    )


if __name__ == "__main__":
    run(parse_args())
