"""Loading click logs, ID mapping, the train/test split, the synthetic generator and personas."""

from __future__ import annotations

import pandas as pd
import pytest

from perspect.data import basic_preprocess_ids, load_csv_df, make_synthetic_df, split_by_date
from perspect.personas import fit_train_only_personas, user_behavior_features

# ---------------------------------------------------------------------------
# Loading a CSV click log
# ---------------------------------------------------------------------------


def test_sample_csv_loads_with_the_documented_columns(sample_csv):
    df = load_csv_df(str(sample_csv), top_categories=10)
    assert {"user_id", "article_id", "timestamp", "category", "local_global"} <= set(df.columns)
    assert len(df) == 5360
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


@pytest.mark.parametrize("missing", ["user_id", "article_id", "timestamp", "category"])
def test_csv_without_a_required_column_is_rejected(make_clicks, tmp_path, missing):
    clicks = make_clicks([("u1", 1, "2025-03-01 08:00", "News", "local")])
    path = tmp_path / "clicks.csv"
    clicks.drop(columns=[missing]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=missing):
        load_csv_df(str(path))


def test_csv_without_locality_gets_one_placeholder_label(make_clicks, tmp_path):
    clicks = make_clicks(
        [
            ("u1", 1, "2025-03-01 08:00", "News", "local"),
            ("u1", 2, "2025-03-01 08:05", "Sports", "non-local"),
        ]
    )
    path = tmp_path / "clicks.csv"
    clicks.drop(columns=["local_global"]).to_csv(path, index=False)
    df = load_csv_df(str(path))
    assert df["local_global"].unique().tolist() == ["dummy"]


def test_only_the_most_frequent_categories_are_kept(make_clicks, tmp_path):
    categories = ["News"] * 5 + ["Sports"] * 3 + ["Weather"]
    clicks = make_clicks([("u1", i, f"2025-03-01 08:{i:02d}", cat, "local") for i, cat in enumerate(categories)])
    path = tmp_path / "clicks.csv"
    clicks.to_csv(path, index=False)
    assert set(load_csv_df(str(path), top_categories=2)["category"]) == {"News", "Sports"}
    assert set(load_csv_df(str(path), top_categories=0)["category"]) == {
        "News",
        "Sports",
        "Weather",
    }


# ---------------------------------------------------------------------------
# ID mapping and the date split
# ---------------------------------------------------------------------------


def test_preprocessing_drops_short_reader_days_and_reserves_id_zero_for_padding(make_clicks):
    raw = make_clicks(
        [
            ("u1", 101, "2025-03-01 08:00", "News", "local"),
            ("u1", 102, "2025-03-01 08:05", "News", "local"),
            ("u1", 103, "2025-03-01 08:10", "Sports", "local"),
            ("u1", 104, "2025-03-02 09:00", "Sports", "local"),  # a single click that day
            ("u2", 101, "2025-03-01 10:00", "News", "local"),
            ("u2", 105, "2025-03-01 10:05", "News", "non-local"),
        ]
    )
    df, item2idx, user2idx = basic_preprocess_ids(raw, min_session_length=2)

    assert len(df) == 5
    assert 104 not in item2idx
    assert sorted(item2idx.values()) == [1, 2, 3, 4]  # 0 is never assigned to an article
    assert sorted(df["aid"].unique()) == [1, 2, 3, 4]
    assert user2idx == {"u1": 0, "u2": 1}
    assert df.loc[df["user_id"] == "u2", "user_idx"].unique().tolist() == [1]
    assert df["date"].nunique() == 1


def test_split_puts_the_earliest_days_in_train_and_the_following_days_in_test(sample):
    train, test = split_by_date(sample.df, n_train_days=10, n_test_days=3)
    assert train["date"].nunique() == 10
    assert test["date"].nunique() == 3
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(sample.df)


def test_split_uses_the_days_that_exist_when_fewer_test_days_remain(sample):
    _, test = split_by_date(sample.df, n_train_days=12, n_test_days=3)
    assert test["date"].nunique() == 1


def test_split_needs_at_least_one_day_after_the_training_days(sample):
    with pytest.raises(ValueError, match="Not enough dates"):
        split_by_date(sample.df, n_train_days=13, n_test_days=3)


# ---------------------------------------------------------------------------
# Synthetic click logs
# ---------------------------------------------------------------------------


def synthetic(seed: int) -> pd.DataFrame:
    return make_synthetic_df(
        n_users=30,
        n_items=60,
        n_sessions=200,
        n_train_days=5,
        n_test_days=2,
        max_len=6,
        min_session_length=2,
        seed=seed,
    )


def test_synthetic_log_has_the_expected_shape():
    df = synthetic(seed=3)
    assert {"user_id", "article_id", "timestamp", "category", "local_global"} <= set(df.columns)
    assert df["article_id"].between(1, 60).all()
    assert set(df["category"]) <= {"Sports", "News", "Life and Culture"}
    assert set(df["local_global"]) <= {"local", "non-local"}
    assert df["user_id"].nunique() <= 30

    days = df["timestamp"].dt.normalize()
    assert days.min() >= pd.Timestamp("2023-01-01")
    assert days.max() <= pd.Timestamp("2023-01-07")  # 5 train days + 2 test days


def test_synthetic_articles_keep_one_topic_and_one_locality():
    df = synthetic(seed=3)
    labels_per_article = df.groupby("article_id")[["category", "local_global"]].nunique()
    assert (labels_per_article == 1).all().all()


def test_synthetic_log_is_reproducible_from_its_seed():
    pd.testing.assert_frame_equal(synthetic(seed=3), synthetic(seed=3))
    assert not synthetic(seed=3).equals(synthetic(seed=4))


# ---------------------------------------------------------------------------
# Personas (used only by CSPC and the persona-feature diagnostic)
# ---------------------------------------------------------------------------


def test_behavior_features_are_shares_of_each_readers_clicks():
    clicks = pd.DataFrame(
        {
            "user_id": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "category": ["Sports", "Sports", "News", "News", "News", "News", "News", "News"],
            "local_global": ["local", "local", "non-local", "non-local"] + ["local"] * 4,
        }
    )
    feat = user_behavior_features(clicks, categories=["News", "Sports", "Weather"], localities=["local", "non-local"])

    assert feat.columns.tolist() == [
        "loc_local",
        "loc_non-local",
        "cat_News",
        "cat_Sports",
        "cat_Weather",
        "cl_News__local",
        "cl_News__non-local",
        "cl_Sports__local",
        "cl_Sports__non-local",
        "cl_Weather__local",
        "cl_Weather__non-local",
    ]
    assert feat.loc["a"].tolist() == [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    assert feat.loc["b"].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_behavior_features_of_an_empty_log_are_empty():
    empty = pd.DataFrame({"user_id": [], "category": [], "local_global": []})
    assert user_behavior_features(empty, ["News"], ["local"]).empty


def test_every_reader_gets_exactly_one_persona(sample):
    assert sample.persona_meta["n_clusters"] == 3
    assert set(sample.train["persona"]) == {0, 1, 2}
    assert (sample.train.groupby("user_id")["persona"].nunique() == 1).all()
    assert sum(sample.persona_meta["cluster_counts"].values()) == sample.train["user_id"].nunique()


def test_test_period_personas_come_from_the_training_period(sample):
    train_persona = sample.train.groupby("user_id")["persona"].first()
    seen_in_train = sample.test[sample.test["user_id"].isin(train_persona.index)]
    assert len(seen_in_train) > 0
    assert (seen_in_train["persona"] == seen_in_train["user_id"].map(train_persona)).all()


def test_readers_unseen_in_training_get_the_most_common_persona(sample):
    test = sample.test.copy()
    test.loc[test.index[:5], "user_id"] = "reader_who_never_appears_in_train"
    _, test_out, meta = fit_train_only_personas(sample.train, test, n_personas=3, seed=42)
    newcomers = test_out[test_out["user_id"] == "reader_who_never_appears_in_train"]
    assert newcomers["persona"].unique().tolist() == [meta["majority_persona"]]


def test_personas_do_not_depend_on_test_period_behavior(sample):
    # Rewrite every test-period click to the same topic and locality. If any
    # test-period information leaked into the clustering, the training-period
    # personas would move.
    altered_test = sample.test.copy()
    altered_test["category"] = sample.test["category"].iloc[0]
    altered_test["local_global"] = "local"
    train_out, _, _ = fit_train_only_personas(sample.train, altered_test, n_personas=3, seed=42)
    assert train_out["persona"].tolist() == sample.train["persona"].tolist()


def test_persona_count_is_capped_by_the_number_of_readers(make_clicks):
    raw = make_clicks(
        [
            ("u1", 1, "2025-03-01 08:00", "News", "local"),
            ("u1", 2, "2025-03-01 08:05", "News", "local"),
            ("u2", 3, "2025-03-01 09:00", "Sports", "non-local"),
            ("u2", 4, "2025-03-01 09:05", "Sports", "non-local"),
        ]
    )
    df, _, _ = basic_preprocess_ids(raw, min_session_length=2)
    train_out, _, meta = fit_train_only_personas(df, df.iloc[:0], n_personas=3, seed=0)
    assert meta["n_clusters"] == 2
    assert train_out.groupby("user_id")["persona"].first().nunique() == 2
