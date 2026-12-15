"""Inference: next-word prediction + iterative generation (requirements 4.4 / 4.5)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import OOV_ID, PAD_ID
from .preprocessing import pad_pre
from .tokenizer import WordTokenizer


@dataclass
class Prediction:
    input_text: str
    tokens: list[str]
    token_ids: list[int]
    oov_tokens: list[str]
    predictions: list[dict]  # [{"word":..., "probability":...}] best first
    warnings: list[str] = field(default_factory=list)

    @property
    def next_word(self) -> str:
        return self.predictions[0]["word"]

    @property
    def probability(self) -> float:
        return self.predictions[0]["probability"]


class NextWordPredictor:
    def __init__(self, model, tokenizer: WordTokenizer, max_seq_len: int, meta: dict | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.meta = meta or {}
        self.vocab_size = int(model.output_shape[-1])

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_artifacts(cls, artifact_dir: str | Path) -> "NextWordPredictor":
        import keras

        d = Path(artifact_dir)
        for name in ("model.keras", "tokenizer.json", "config.json"):
            if not (d / name).exists():
                raise FileNotFoundError(
                    f"Missing {d / name}. Run `python -m nwp.train` (or `python -m nwp.import_notebook`) first."
                )
        meta = json.loads((d / "config.json").read_text())
        model = keras.models.load_model(d / "model.keras", compile=False)
        tok = WordTokenizer.load(d / "tokenizer.json")
        return cls(model, tok, int(meta["max_seq_len"]), meta)

    # --------------------------------------------------------------- internals
    def _encode(self, text: str):
        tokens = self.tokenizer.tokenize(text)
        ids = [self.tokenizer.word_to_id(t) for t in tokens]
        oov = [t for t, i in zip(tokens, ids) if i == OOV_ID]
        return tokens, ids, oov

    def _probs(self, ids: list[int]) -> np.ndarray:
        """Softmax distribution over the vocabulary for the next word."""
        if not ids:  # nothing usable -> behave as if the context were one unknown word
            ids = [OOV_ID]
        x = np.asarray([pad_pre(ids, self.max_seq_len)], dtype=np.int32)
        return np.asarray(self.model(x, training=False)[0], dtype=np.float64)

    @staticmethod
    def _mask_special(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        q[PAD_ID] = 0.0
        q[OOV_ID] = 0.0  # never *suggest* <OOV> / padding as a next word
        return q

    @staticmethod
    def _block_repeats(p: np.ndarray, ids: list[int], n: int) -> np.ndarray:
        q = p.copy()
        if ids:
            q[ids[-1]] = 0.0
        if n >= 2 and len(ids) >= n - 1:
            prefix = tuple(ids[-(n - 1):])
            for i in range(len(ids) - n + 1):
                if tuple(ids[i:i + n - 1]) == prefix:
                    q[ids[i + n - 1]] = 0.0
        return q if q.sum() > 0 else p  # never block everything (tiny vocabularies)

    # ------------------------------------------------------------------ public
    def predict_next(self, text: str, top_k: int = 5) -> Prediction:
        tokens, ids, oov = self._encode(text)
        warnings: list[str] = []
        if not tokens:
            warnings.append("No usable words in the input; predicting from an empty context.")
        if oov:
            warnings.append(
                f"{len(oov)} unseen word(s) mapped to <OOV>: {', '.join(oov)}. "
                "Prediction relies on the remaining context."
            )
        probs = self._probs(ids)  # raw model probabilities (reported as-is)
        ranked = self._mask_special(probs)
        k = min(top_k, len(ranked) - 2)
        top = np.argpartition(-ranked, k - 1)[:k]
        top = top[np.argsort(-ranked[top])]
        preds = [
            {"word": self.tokenizer.id_to_word(int(i)), "probability": round(float(probs[i]), 6)}
            for i in top
        ]
        return Prediction(text, tokens, ids, oov, preds, warnings)

    def generate(
        self,
        seed_text: str,
        num_words: int = 10,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.3,
        repetition_window: int = 10,
        no_repeat_ngram_size: int = 3,
        seed: int | None = None,
    ) -> list[str]:
        """Feed each prediction back in as input (iterative generation).

        ``temperature <= 0`` is greedy decoding (deterministic, but loops easily).
        Otherwise: repetition penalty -> temperature -> top-k -> top-p (nucleus) -> sample.
        Independently of that, a word may never repeat the previous word, and no n-gram
        (default trigram) may occur twice - a hard stop for the loops greedy decoding falls into.
        """
        rng = np.random.default_rng(seed)
        _, ids, _ = self._encode(seed_text)
        out_words: list[str] = []
        for _ in range(num_words):
            p = self._mask_special(self._probs(ids))
            if repetition_penalty and repetition_penalty != 1.0:
                for t in set(ids[-repetition_window:]):
                    p[t] /= repetition_penalty
            p = self._block_repeats(p, ids, no_repeat_ngram_size)
            p /= p.sum()
            if temperature <= 0:
                nxt = int(np.argmax(p))
            else:
                logits = np.log(p + 1e-12) / temperature
                if 0 < top_k < len(logits):
                    cutoff = np.partition(logits, -top_k)[-top_k]
                    logits[logits < cutoff] = -np.inf
                q = np.exp(logits - logits.max())
                q /= q.sum()
                if 0 < top_p < 1.0:
                    order = np.argsort(-q)
                    csum = np.cumsum(q[order])
                    keep = order[: int(np.searchsorted(csum, top_p) + 1)]
                    mask = np.zeros_like(q)
                    mask[keep] = q[keep]
                    q = mask / mask.sum()
                nxt = int(rng.choice(len(q), p=q))
            ids.append(nxt)
            out_words.append(self.tokenizer.id_to_word(nxt))
        return out_words

    def info(self) -> dict:
        return {
            "model_type": self.meta.get("model_type", "unknown"),
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "embedding_dim": self.meta.get("embedding_dim"),
            "rnn_units": self.meta.get("rnn_units"),
            "parameters": int(self.model.count_params()),
            "source": self.meta.get("source"),
        }
