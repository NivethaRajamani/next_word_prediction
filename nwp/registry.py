"""Serves several trained models (SimpleRNN / LSTM / GRU) that share one tokenizer."""
from __future__ import annotations

import json
from pathlib import Path

from .model import MODEL_TYPES
from .predictor import NextWordPredictor
from .tokenizer import WordTokenizer


class ModelRegistry:
    def __init__(self, predictors: dict[str, NextWordPredictor], default: str, metrics: dict | None = None):
        if default not in predictors:
            raise ValueError(f"default model '{default}' not among {list(predictors)}")
        self.predictors = predictors
        self.default = default
        self.metrics = metrics or {}

    @property
    def names(self) -> list[str]:
        return list(self.predictors)

    def get(self, name: str | None = None) -> tuple[str, NextWordPredictor]:
        name = name or self.default
        if name not in self.predictors:
            raise KeyError(name)
        return name, self.predictors[name]

    def listing(self) -> list[dict]:
        out = []
        for name, pred in self.predictors.items():
            test = (self.metrics.get(name) or {}).get("test") or {}
            out.append({
                "name": name,
                "is_default": name == self.default,
                "parameters": int(pred.model.count_params()),
                "perplexity": test.get("perplexity"),
                "top_1_accuracy": test.get("top_1_accuracy"),
                "top_5_accuracy": test.get("top_5_accuracy"),
            })
        return out

    @classmethod
    def from_artifacts(cls, artifact_dir: str | Path) -> "ModelRegistry":
        import keras

        d = Path(artifact_dir)
        for f in ("tokenizer.json", "config.json"):
            if not (d / f).exists():
                raise FileNotFoundError(
                    f"Missing {d / f}. Run `python -m nwp.train` (or `python -m nwp.import_notebook`) first."
                )
        meta = json.loads((d / "config.json").read_text())
        tok = WordTokenizer.load(d / "tokenizer.json")
        metrics_path = d / "metrics.json"
        metrics = json.loads(metrics_path.read_text()).get("results", {}) if metrics_path.exists() else {}

        files = sorted((d / "models").glob("*.keras")) if (d / "models").is_dir() else []
        if files:
            named = {f.stem: f for f in files}
        elif (d / "model.keras").exists():  # e.g. a single model imported from the notebook
            named = {meta.get("model_type", "model"): d / "model.keras"}
        else:
            raise FileNotFoundError(f"No model files in {d}. Run `python -m nwp.train` first.")

        order = {n: i for i, n in enumerate(MODEL_TYPES)}
        predictors = {}
        for name in sorted(named, key=lambda n: order.get(n, 99)):
            model = keras.models.load_model(named[name], compile=False)
            predictors[name] = NextWordPredictor(model, tok, int(meta["max_seq_len"]), {**meta, "model_type": name})
        default = meta.get("model_type")
        return cls(predictors, default if default in predictors else next(iter(predictors)), metrics)
