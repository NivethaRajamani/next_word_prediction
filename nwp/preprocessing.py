"""Sentence splitting and supervised sequence construction (stages 2-4)."""
from __future__ import annotations

import re

import numpy as np

from .config import PAD_ID
from .tokenizer import WordTokenizer
from .utils import get_logger

log = get_logger("preprocess")

_FALLBACK_SPLIT = re.compile(r"(?<=[.!?])\s+")
_nltk_ready: bool | None = None


def _ensure_nltk() -> bool:
    global _nltk_ready
    if _nltk_ready is not None:
        return _nltk_ready
    try:
        import nltk

        for res, pkg in (("tokenizers/punkt_tab", "punkt_tab"), ("tokenizers/punkt", "punkt")):
            try:
                nltk.data.find(res)
            except LookupError:
                nltk.download(pkg, quiet=True)
        from nltk.tokenize import sent_tokenize

        sent_tokenize("Check. Works.")
        _nltk_ready = True
    except Exception as exc:  # offline / missing data
        log.warning("NLTK punkt unavailable (%s); using regex sentence splitter", exc)
        _nltk_ready = False
    return _nltk_ready


def split_sentences(articles, min_words: int = 2) -> list[str]:
    """Articles -> sentences with at least ``min_words`` words."""
    use_nltk = _ensure_nltk()
    if use_nltk:
        from nltk.tokenize import sent_tokenize as splitter
    else:
        splitter = _FALLBACK_SPLIT.split
    out: list[str] = []
    for article in articles:
        for s in splitter(article):
            s = s.strip()
            if len(s.split()) >= min_words:
                out.append(s)
    return out


def pad_pre(seq: list[int], max_len: int) -> list[int]:
    """Keep the last ``max_len`` ids and left-pad with PAD_ID (Keras 'pre' padding)."""
    seq = seq[-max_len:]
    return [PAD_ID] * (max_len - len(seq)) + seq


def build_sequences(sentences: list[str], tokenizer: WordTokenizer, max_len: int):
    """Sliding-prefix supervision.

    For the sentence ``w1 w2 w3 w4`` this yields (w1 -> w2), (w1 w2 -> w3),
    (w1 w2 w3 -> w4); inputs are left-padded / left-truncated to ``max_len``.
    """
    rows: list[list[int]] = []
    targets: list[int] = []
    for sent in sentences:
        ids = tokenizer.encode(sent)
        for i in range(1, len(ids)):
            rows.append(pad_pre(ids[:i], max_len))
            targets.append(ids[i])
    X = np.asarray(rows, dtype=np.int32).reshape(-1, max_len)
    y = np.asarray(targets, dtype=np.int32)
    return X, y


def sample_sentences(sentences: list[str], fraction: float, seed: int) -> list[str]:
    if fraction >= 1.0:
        return sentences
    rng = np.random.default_rng(seed)
    n = max(1, int(len(sentences) * fraction))
    idx = rng.choice(len(sentences), size=n, replace=False)
    return [sentences[i] for i in sorted(idx)]
