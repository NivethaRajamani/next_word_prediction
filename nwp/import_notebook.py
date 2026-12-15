"""Bring the artifacts from the original Colab notebook into this project.

The notebook saved ``next_word_prediction_model.keras`` and a pickled Keras
``Tokenizer`` (``tokenizer.pkl``). This converts the tokenizer to portable JSON
(identical word indices) and registers the model so the API/CLI can use it:

    python -m nwp.import_notebook --model next_word_prediction_model.keras \
                                  --tokenizer tokenizer.pkl --model-type GRU

Only unpickle files you created yourself.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

from .config import Config, OOV_TOKEN
from .tokenizer import WordTokenizer
from .utils import get_logger

log = get_logger("import")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--model-type", default="GRU")
    p.add_argument("--max-seq-len", type=int, default=Config.max_seq_len)
    p.add_argument("--artifact-dir", type=Path, default=Config.artifact_dir)
    a = p.parse_args()

    import keras

    model = keras.models.load_model(a.model, compile=False)
    with open(a.tokenizer, "rb") as fh:
        old = pickle.load(fh)  # needs the Keras Tokenizer class importable

    new = WordTokenizer(num_words=old.num_words or 10**9, min_count=1,
                        oov_token=old.oov_token or OOV_TOKEN)
    new.word_index = {w: int(i) for w, i in old.word_index.items()}
    new._rebuild()

    out_dim = int(model.output_shape[-1])
    if new.vocab_size != out_dim:
        raise SystemExit(f"Vocabulary mismatch: tokenizer={new.vocab_size}, model output={out_dim}")
    seq_len = int(model.input_shape[1] or a.max_seq_len)

    a.artifact_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.model, a.artifact_dir / "model.keras")
    new.save(a.artifact_dir / "tokenizer.json")
    meta = {
        "model_type": a.model_type, "max_seq_len": seq_len, "vocab_size": out_dim,
        "embedding_dim": int(model.layers[0].output_dim), "rnn_units": int(model.layers[1].units),
        "seed": Config.seed, "min_word_count": 1, "source": "imported from Colab notebook",
    }
    (a.artifact_dir / "config.json").write_text(json.dumps(meta, indent=2))
    log.info("Imported model (vocab=%d, seq_len=%d) into %s", out_dim, seq_len, a.artifact_dir)


if __name__ == "__main__":
    main()
