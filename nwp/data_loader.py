"""Loading, cleaning and splitting the raw corpus (stage 1 of the pipeline)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config
from .utils import get_logger

log = get_logger("data")

_TAG = re.compile(r"<[^>]+>")
# Truncated tags such as "strong>TOKYO:" that the regex above cannot see.
_STRAY_TAG = re.compile(r"(?:(?<=\s)|^)/?(?:strong|em|b|i|p|br|div|span)>", re.IGNORECASE)
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text)
    text = _TAG.sub(" ", text)
    text = _STRAY_TAG.sub(" ", text)
    text = text.replace("\xa0", " ")
    return _WS.sub(" ", text).strip()


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put your CSV there or pass --data <path>."
        )
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252")


def prepare_dataframe(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if cfg.text_column not in df.columns:
        raise KeyError(f"Column '{cfg.text_column}' not in dataset; found {list(df.columns)}")
    before = len(df)
    df = df.dropna(subset=[cfg.text_column]).drop_duplicates()
    df = df.drop_duplicates(subset=[cfg.text_column]).copy()
    df["clean_text"] = df[cfg.text_column].apply(clean_text)
    log.info("Articles: %d -> %d after dropping empty/duplicate rows", before, len(df))
    return df


def split_articles(df: pd.DataFrame, cfg: Config):
    """Split at *article* level (no sentence from a test article leaks into training)."""
    strat = df[cfg.label_column] if cfg.label_column and cfg.label_column in df.columns else None
    held = cfg.val_size + cfg.test_size
    train_df, temp_df = train_test_split(
        df, test_size=held, random_state=cfg.seed, stratify=strat
    )
    strat_t = temp_df[cfg.label_column] if strat is not None else None
    val_df, test_df = train_test_split(
        temp_df, test_size=cfg.test_size / held, random_state=cfg.seed, stratify=strat_t
    )
    log.info("Split articles -> train %d | val %d | test %d", len(train_df), len(val_df), len(test_df))
    return train_df, val_df, test_df
