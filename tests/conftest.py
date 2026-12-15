import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nwp.config import Config  # noqa: E402
from nwp import train  # noqa: E402

SUBJ = ["the government", "the company", "the team", "scientists", "the minister", "the bank", "the captain"]
VERB = ["has announced", "plans to launch", "will report", "has discovered", "is helping", "decided to cut"]
OBJ = ["new rates for the market", "a record season in the league", "better results this year",
       "the first match of the series", "public transport fares", "strong growth in exports"]


def _article(rng):
    sents = [f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)}." for _ in range(rng.randint(4, 8))]
    return "<p>KARACHI: " + " ".join(sents) + " </p>"


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory):
    rng = random.Random(0)
    rows = [{"Article": _article(rng), "Date": "1/1/2015", "Heading": "h", "NewsType": rng.choice(["business", "sports"])}
            for _ in range(160)]
    rows += rows[:5]  # duplicates must be dropped
    p = tmp_path_factory.mktemp("data") / "news.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def tiny_cfg(csv_path, tmp_path_factory):
    return Config(
        data_path=csv_path, artifact_dir=tmp_path_factory.mktemp("artifacts"),
        model_types=("SimpleRNN", "GRU"), embedding_dim=16, rnn_units=16, epochs=2, batch_size=64,
        train_sample_fraction=1.0, val_sample_fraction=1.0, min_word_count=2,
    )


@pytest.fixture(scope="session")
def trained(tiny_cfg):
    """Runs the real training pipeline end-to-end on the synthetic corpus."""
    train.run(tiny_cfg)
    return tiny_cfg.artifact_dir
