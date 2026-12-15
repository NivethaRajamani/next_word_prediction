"""Model definition: trainable Embedding -> {SimpleRNN | LSTM | GRU} -> Dropout -> softmax."""
from __future__ import annotations

from .config import Config

MODEL_TYPES = ("SimpleRNN", "LSTM", "GRU")


def build_model(model_type: str, vocab_size: int, cfg: Config):
    import keras
    from keras import layers

    rnn_layers = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}
    if model_type not in rnn_layers:
        raise ValueError(f"Unknown model type '{model_type}'. Choose from {MODEL_TYPES}")

    model = keras.Sequential(
        [
            keras.Input(shape=(cfg.max_seq_len,), dtype="int32"),
            # Dense, trainable word vectors (requirement 4.2) - no one-hot inputs.
            # mask_zero lets the RNN ignore the left-padding.
            layers.Embedding(vocab_size, cfg.embedding_dim, mask_zero=True, name="embedding"),
            rnn_layers[model_type](cfg.rnn_units, name="rnn"),
            layers.Dropout(cfg.dropout, name="dropout"),
            layers.Dense(vocab_size, activation="softmax", name="next_word"),
        ],
        name=f"next_word_{model_type.lower()}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(cfg.learning_rate, clipnorm=cfg.clipnorm),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "sparse_categorical_accuracy",
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top_3_accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top_5_accuracy"),
        ],
    )
    return model
