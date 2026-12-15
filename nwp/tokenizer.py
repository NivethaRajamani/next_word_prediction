"""Word-level tokenizer.

Behaves like ``tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>", lower=True)``
(same filters, same frequency-ranked indices, <OOV>=1) so indices match the notebook,
but it is JSON-serialisable (no pickle), has no TensorFlow dependency, and adds
``min_count`` so rare words can be mapped to <OOV> during training.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import OOV_ID, OOV_TOKEN

# Same punctuation filter Keras uses (apostrophes are kept: "don't" stays one word).
_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
_TRANSLATE = str.maketrans({c: " " for c in _FILTERS})


class WordTokenizer:
    def __init__(self, num_words: int = 30_000, min_count: int = 1, oov_token: str = OOV_TOKEN):
        self.num_words = num_words
        self.min_count = min_count
        self.oov_token = oov_token
        self.word_index: dict[str, int] = {oov_token: OOV_ID}
        self._index_word: dict[int, str] = {OOV_ID: oov_token}

    # ------------------------------------------------------------------ text
    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lower-case, strip punctuation, split on whitespace."""
        return [w for w in str(text).lower().translate(_TRANSLATE).split(" ") if w]

    # ------------------------------------------------------------------- fit
    def fit(self, texts: list[str]) -> "WordTokenizer":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(self.tokenize(t))
        # most_common is stable for ties (first-seen order), like Keras.
        ranked = [w for w, c in counts.most_common() if c >= self.min_count]
        self.word_index = {self.oov_token: OOV_ID}
        for i, w in enumerate(ranked, start=OOV_ID + 1):
            self.word_index[w] = i
        self._rebuild()
        return self

    def _rebuild(self) -> None:
        self._index_word = {i: w for w, i in self.word_index.items() if i < self.vocab_size}

    # ---------------------------------------------------------------- lookup
    @property
    def vocab_size(self) -> int:
        """Embedding / softmax size (index 0 is padding)."""
        return min(self.num_words, len(self.word_index) + 1)

    def word_to_id(self, word: str) -> int:
        i = self.word_index.get(word)
        return OOV_ID if i is None or i >= self.num_words else i

    def id_to_word(self, idx: int) -> str:
        return self._index_word.get(idx, self.oov_token)

    def is_known(self, word: str) -> bool:
        return self.word_to_id(word) != OOV_ID

    def encode(self, text: str) -> list[int]:
        return [self.word_to_id(w) for w in self.tokenize(text)]

    def encode_many(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "num_words": self.num_words,
            "min_count": self.min_count,
            "oov_token": self.oov_token,
            "word_index": self.word_index,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(p["num_words"], p.get("min_count", 1), p["oov_token"])
        tok.word_index = {w: int(i) for w, i in p["word_index"].items()}
        tok._rebuild()
        return tok
