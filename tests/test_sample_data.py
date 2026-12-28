"""The made-up sample in sample_data/ and scripts/make_sample_data.py, which generates it."""

from __future__ import annotations

import sys

import make_sample_data
import pandas as pd

# Defaults of scripts/make_sample_data.py, which produced the committed file.
DEFAULTS = {"n_users": 150, "n_articles": 300, "n_days": 13, "seed": 7}


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def test_committed_sample_is_exactly_what_the_generator_produces(sample_csv):
    # Proves the provenance claim in the README: the sample is random-number
    # output and nothing else. If this fails, regenerate it with
    # `python scripts/make_sample_data.py` or revert the change to the generator.
    committed = sample_csv.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert csv_text(make_sample_data.make_sample(**DEFAULTS)) == committed


def test_sample_has_the_documented_input_format(sample_csv):
    df = pd.read_csv(sample_csv, parse_dates=["timestamp"])
    assert df.columns.tolist() == ["user_id", "article_id", "timestamp", "category", "local_global"]
    assert not df.isna().any().any()
    assert set(df["local_global"]) == {"local", "non-local"}
    assert set(df["category"]) == set(make_sample_data.CATEGORIES)
    assert df["user_id"].str.fullmatch(r"sample_user_\d{3}").all()
    assert df["user_id"].nunique() == DEFAULTS["n_users"]
    assert df["timestamp"].dt.normalize().nunique() == DEFAULTS["n_days"]


def test_each_sample_article_has_one_topic_and_one_locality(sample_csv):
    df = pd.read_csv(sample_csv)
    assert (df.groupby("article_id")[["category", "local_global"]].nunique() == 1).all().all()


def test_generator_output_depends_only_on_its_arguments():
    small = {"n_users": 5, "n_articles": 40, "n_days": 4}
    first = make_sample_data.make_sample(**small, seed=1)
    pd.testing.assert_frame_equal(first, make_sample_data.make_sample(**small, seed=1))
    assert not first.equals(make_sample_data.make_sample(**small, seed=2))


def test_command_line_writes_a_csv_where_it_is_told_to(tmp_path, monkeypatch, capsys):
    out = tmp_path / "nested" / "clicks.csv"
    argv = [
        "make_sample_data.py",
        "--n-users",
        "5",
        "--n-articles",
        "40",
        "--n-days",
        "4",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    make_sample_data.main()

    written = pd.read_csv(out)
    assert written["user_id"].nunique() <= 5
    assert f"made-up clicks from {written['user_id'].nunique()} made-up users" in capsys.readouterr().out
