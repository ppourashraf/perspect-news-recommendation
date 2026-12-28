"""Shared fixtures for the test suite.

The tests need the package installed (`pip install -e ".[dev]"`). The original
scripts in `paper_scripts/` and the helper scripts in `scripts/` are made
importable here, so tests can compare the package with them.
"""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from perspect.data import basic_preprocess_ids, load_csv_df, split_by_date
from perspect.personas import fit_train_only_personas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

# The split used by scripts/run_sample.sh.
SAMPLE_TRAIN_DAYS = 10
SAMPLE_TEST_DAYS = 3


@pytest.fixture(autouse=True, scope="session")
def single_thread():
    torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def fixed_seed():
    """Start every test from the same random state."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_csv() -> Path:
    return ROOT / "sample_data" / "sample_clicks.csv"


@pytest.fixture(scope="session")
def sample(sample_csv):
    """The made-up sample after loading, ID mapping, date split and persona fitting.

    Session-scoped because fitting personas takes a moment. Tests must treat the
    frames as read-only.
    """
    df = load_csv_df(str(sample_csv), top_categories=10)
    df, item2idx, user2idx = basic_preprocess_ids(df, min_session_length=2)
    train, test = split_by_date(df, SAMPLE_TRAIN_DAYS, SAMPLE_TEST_DAYS)
    train, test, persona_meta = fit_train_only_personas(train, test, n_personas=3, seed=42)
    return SimpleNamespace(
        df=df,
        item2idx=item2idx,
        user2idx=user2idx,
        train=train,
        test=test,
        persona_meta=persona_meta,
        num_items=len(item2idx),
        train_items=set(train["aid"].astype(int).unique()),
    )


@pytest.fixture
def make_clicks():
    """Build a small raw click log from (user, article, timestamp, category, locality) rows."""

    def _make(rows, session_ids=None) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=["user_id", "article_id", "timestamp", "category", "local_global"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if session_ids is not None:
            df["session_id"] = session_ids
        return df

    return _make


@pytest.fixture
def two_reader_log(make_clicks):
    """Two readers on one day: u1 clicks four articles, u2 clicks two.

    Prepared the way the package does it, with one persona for everybody, so it
    can go straight into the session builders. After ID mapping, u1's articles
    are 1, 2, 3, 4 and u2's are 5, 6.
    """
    raw = make_clicks(
        [
            ("u1", 101, "2025-03-01 08:00", "Sports", "local"),
            ("u1", 102, "2025-03-01 08:05", "News", "local"),
            ("u1", 103, "2025-03-01 08:10", "Sports", "non-local"),
            ("u1", 104, "2025-03-01 08:15", "News", "non-local"),
            ("u2", 201, "2025-03-01 09:00", "Sports", "local"),
            ("u2", 202, "2025-03-01 09:05", "Sports", "local"),
        ]
    )
    df, item2idx, user2idx = basic_preprocess_ids(raw, min_session_length=2)
    df["persona"] = 0
    return SimpleNamespace(df=df, item2idx=item2idx, user2idx=user2idx)
