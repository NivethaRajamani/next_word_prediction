import json

import numpy as np
import pytest

from nwp.predictor import NextWordPredictor


def test_training_writes_all_artifacts(trained):
    for f in ["model.keras", "tokenizer.json", "config.json", "metrics.json", "history.json", "training_curves.png"]:
        assert (trained / f).exists(), f
    m = json.loads((trained / "metrics.json").read_text())
    assert m["best_model"] in {"SimpleRNN", "GRU"}
    t = m["results"][m["best_model"]]["test"]
    assert t["top_1_accuracy"] <= t["top_3_accuracy"] <= t["top_5_accuracy"] <= 1
    assert t["perplexity"] > 1


@pytest.fixture(scope="module")
def predictor(trained):
    return NextWordPredictor.from_artifacts(trained)


def test_predict_next_ranked_and_valid(predictor):
    r = predictor.predict_next("the government has", top_k=5)
    probs = [p["probability"] for p in r.predictions]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True)
    assert sum(probs) <= 1.0001
    assert all(p["word"] != "<OOV>" for p in r.predictions)
    assert r.next_word == r.predictions[0]["word"]


def test_out_of_vocabulary_degrades_gracefully(predictor):
    r = predictor.predict_next("the government announced zentronix quantumcomputing")
    assert r.oov_tokens == ["zentronix", "quantumcomputing"]
    assert r.predictions and any("unseen" in w for w in r.warnings)


@pytest.mark.parametrize("text", ["", "   ", "!!! ???", "zzzz"])
def test_empty_or_all_unknown_input_does_not_crash(predictor, text):
    assert len(predictor.predict_next(text).predictions) == 5


def test_very_long_input_is_truncated(predictor):
    assert predictor.predict_next("the team " * 200).predictions


def test_generation_length_and_seed_determinism(predictor):
    a = predictor.generate("the team", 8, seed=3)
    b = predictor.generate("the team", 8, seed=3)
    assert len(a) == 8 and a == b
    assert "<OOV>" not in a


def test_greedy_is_deterministic(predictor):
    assert predictor.generate("the bank", 5, temperature=0) == predictor.generate("the bank", 5, temperature=0)


def test_repetition_penalty_reduces_loops(predictor):
    loop = predictor.generate("the", 30, temperature=0, repetition_penalty=1.0)
    pen = predictor.generate("the", 30, temperature=0, repetition_penalty=2.0)
    assert len(set(pen)) >= len(set(loop))


def test_missing_artifacts_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="nwp.train"):
        NextWordPredictor.from_artifacts(tmp_path)
