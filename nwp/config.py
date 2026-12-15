"""Central configuration. Every tunable lives here so runs are reproducible."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

PAD_ID = 0  # reserved by the embedding layer (mask_zero=True)
OOV_ID = 1  # reserved for out-of-vocabulary words
OOV_TOKEN = "<OOV>"


@dataclass
class Config:
    # ---- data ----
    data_path: Path = Path("data/raw/news.csv")
    text_column: str = "Article"
    label_column: str | None = "NewsType"  # used only to stratify the split
    artifact_dir: Path = Path("artifacts")
    seed: int = 42
    val_size: float = 0.10
    test_size: float = 0.10

    # ---- tokenisation / sequences ----
    max_vocab_size: int = 30_000
    # Words seen fewer times than this in the training split become <OOV>.
    # min_word_count=1 reproduces the notebook's vocabulary exactly, but then
    # <OOV> never appears in training and its embedding is never learned.
    min_word_count: int = 2
    max_seq_len: int = 20
    train_sample_fraction: float = 0.20  # notebook trained on 20% of sentences
    val_sample_fraction: float = 0.20

    # ---- model ----
    model_types: tuple[str, ...] = ("SimpleRNN", "LSTM", "GRU")
    embedding_dim: int = 128
    rnn_units: int = 128
    dropout: float = 0.25
    learning_rate: float = 1e-3
    clipnorm: float = 1.0  # guards against exploding gradients

    # ---- training ----
    epochs: int = 10
    batch_size: int = 128
    early_stopping_patience: int = 3

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
