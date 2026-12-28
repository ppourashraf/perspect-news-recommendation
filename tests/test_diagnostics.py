import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import perspect_jsd_diagnostics as original
import pytest
from scipy.spatial.distance import jensenshannon

from perspect import diagnostics


def test_jsd_limits():
    assert diagnostics.jsd_from_arrays(np.array([1, 1]), np.array([5, 5])) == pytest.approx(0, abs=1e-9)
    assert diagnostics.jsd_from_arrays(np.array([1, 0]), np.array([0, 1])) == pytest.approx(1, abs=1e-6)


def test_same_results_as_the_original_script(tmp_path, monkeypatch):
    options = "--dataset csv --csv-path sample_data/sample_clicks.csv --n-train-days 10 --n-test-days 3".split()
    for name, main in [("original", original.main), ("package", diagnostics.main)]:
        monkeypatch.setattr(sys, "argv", ["prog", *options, "--out-dir", str(tmp_path / name)])
        main()
    files = sorted(p.name for p in (tmp_path / "original").glob("*.csv"))
    assert files
    for name in files:
        assert (tmp_path / "package" / name).read_bytes() == (tmp_path / "original" / name).read_bytes(), name


# ---------------------------------------------------------------------------
# Divergence measures
# ---------------------------------------------------------------------------


def test_jsd_matches_scipy_and_is_symmetric():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, q = rng.random(7), rng.random(7)
        expected = jensenshannon(p, q, base=2) ** 2  # scipy returns the square root
        assert diagnostics.jsd_from_arrays(p, q) == pytest.approx(expected, abs=1e-9)
        assert diagnostics.jsd_from_arrays(q, p) == pytest.approx(expected, abs=1e-9)


def test_jsd_works_on_counts_as_well_as_probabilities():
    assert diagnostics.jsd_from_arrays([30, 10], [5, 15]) == pytest.approx(
        diagnostics.jsd_from_arrays([0.75, 0.25], [0.25, 0.75]), abs=1e-9
    )


def test_jsd_is_undefined_when_one_side_has_no_clicks():
    assert math.isnan(diagnostics.jsd_from_arrays([0, 0], [1, 2]))


def test_series_are_aligned_by_topic_before_comparing():
    local = pd.Series({"News": 6, "Sports": 2})
    non_local = pd.Series({"Sports": 1, "Weather": 3, "News": 4})  # other order, extra topic
    expected = diagnostics.jsd_from_arrays([6, 2, 0], [4, 1, 3])
    assert diagnostics.jsd_from_series(local, non_local) == pytest.approx(expected, abs=1e-12)


def test_total_variation_distance():
    same = pd.Series({"News": 2, "Sports": 2})
    assert diagnostics.total_variation_from_series(same, same * 5) == pytest.approx(0.0)
    assert diagnostics.total_variation_from_series(
        pd.Series({"News": 5, "Sports": 5}), pd.Series({"News": 9, "Sports": 1})
    ) == pytest.approx(0.4)
    assert diagnostics.total_variation_from_series(pd.Series({"News": 1}), pd.Series({"Sports": 1})) == pytest.approx(
        1.0
    )


def test_entropy_is_measured_in_bits():
    assert diagnostics.entropy_from_series(pd.Series([5, 5, 5, 5])) == pytest.approx(2.0, abs=1e-9)
    assert diagnostics.entropy_from_series(pd.Series([7])) == pytest.approx(0.0, abs=1e-9)
    assert math.isnan(diagnostics.entropy_from_series(pd.Series([0, 0])))


def test_top_k_overlap_is_the_jaccard_index_of_the_most_clicked_topics():
    a = pd.Series({"News": 9, "Sports": 5, "Arts": 1})
    b = pd.Series({"News": 7, "Weather": 6, "Arts": 2})
    assert diagnostics.topk_overlap(a, b, k=2) == pytest.approx(1 / 3)  # {News, Sports} vs {News, Weather}
    assert diagnostics.topk_overlap(a, a, k=2) == pytest.approx(1.0)


def test_numeric_summary_skips_missing_values():
    summary = diagnostics.summarize_numeric([1.0, 2.0, 3.0, 4.0, float("nan"), float("inf")])
    assert summary["n"] == 4
    assert (summary["mean"], summary["median"]) == (2.5, 2.5)
    assert (summary["min"], summary["max"]) == (1.0, 4.0)
    assert diagnostics.summarize_numeric([])["n"] == 0
    assert diagnostics.summarize_numeric([])["median"] is None


def test_summary_values_are_made_json_safe():
    payload = {
        "path": Path("out") / "report.md",
        "count": np.int64(3),
        "share": np.float64(0.25),
        "missing": np.float64("nan"),
        "values": np.array([1, 2]),
        "when": pd.Timestamp("2025-03-01"),
        1: ("a", "b"),
    }
    cleaned = diagnostics.safe_json(payload)
    assert cleaned == {
        "path": str(Path("out") / "report.md"),
        "count": 3,
        "share": 0.25,
        "missing": None,
        "values": [1, 2],
        "when": "2025-03-01T00:00:00",
        "1": ["a", "b"],
    }
    json.dumps(cleaned)  # must not raise


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


@pytest.fixture
def clicks() -> pd.DataFrame:
    """Reader r1 reads different topics locally and non-locally; reader r2 does not."""
    rows = (
        [("r1", "Sports", "local")] * 3
        + [("r1", "News", "non-local")] * 3
        + [("r2", "News", "local")] * 2
        + [("r2", "News", "non-local")] * 2
        + [("r3", "Sports", "local")] * 4  # no non-local clicks at all
    )
    return pd.DataFrame(rows, columns=["user_id", "category", "local_global"])


def test_global_table_compares_local_and_non_local_topic_mixes(clicks):
    row = diagnostics.global_context_jsd(clicks, "train", "category")
    assert (row["n_rows"], row["n_local"], row["n_nonlocal"]) == (14, 9, 5)
    assert row["local_share"] == pytest.approx(9 / 14)
    # Local clicks: Sports 7, News 2. Non-local clicks: News 5.
    assert row["jsd_local_vs_nonlocal"] == pytest.approx(diagnostics.jsd_from_arrays([2, 7], [5, 0]))
    assert row["tvd_local_vs_nonlocal"] == pytest.approx(7 / 9)


def test_reader_table_needs_enough_clicks_on_both_sides(clicks):
    table = diagnostics.user_jsd_table(clicks, "train", "category", min_local=2, min_nonlocal=2)
    assert table["user_id"].tolist() == ["r1", "r2"]  # r3 has no non-local clicks
    by_reader = table.set_index("user_id")
    assert by_reader.loc["r1", "jsd"] == pytest.approx(1.0, abs=1e-6)  # disjoint topics
    assert by_reader.loc["r2", "jsd"] == pytest.approx(0.0, abs=1e-9)  # same topics
    assert by_reader["jsd_bucket"].astype(str).to_dict() == {
        "r1": "high_>0.30",
        "r2": "very_low_<=0.05",
    }

    assert diagnostics.user_jsd_table(clicks, "train", "category", min_local=3, min_nonlocal=3)["user_id"].tolist() == [
        "r1"
    ]


def test_target_cases_flag_what_the_evaluation_would_skip():
    log = pd.DataFrame(
        {
            "user_id": ["r1"] * 4,
            "date": ["2025-03-11"] * 4,
            "timestamp": pd.date_range("2025-03-11 08:00", periods=4, freq="min"),
            "aid": [9, 1, 8, 2],  # articles 8 and 9 never appear in training
            "category": ["News", "News", "Sports", "Sports"],
            "local_global": ["local", "non-local", "local", "non-local"],
        }
    )
    cases = diagnostics.build_target_cases(log, ["user_id", "date"], "prefix", train_items={1, 2, 3})

    assert cases["target_aid"].tolist() == [1, 8, 2]
    assert cases["prefix_len"].tolist() == [1, 2, 3]
    assert cases["target_segment"].tolist() == [
        "News__non-local",
        "Sports__local",
        "Sports__non-local",
    ]
    # Target 1 follows only an unseen article; target 8 is itself unseen; target 2 is fine.
    assert cases["context_has_train_item"].tolist() == [False, True, True]
    assert cases["target_in_train"].tolist() == [True, False, True]
    assert cases["valid_eval"].tolist() == [False, False, True]

    last = diagnostics.build_target_cases(log, ["user_id", "date"], "last", train_items={1, 2, 3})
    assert last["target_aid"].tolist() == [2]


def test_shift_table_compares_training_and_evaluation_targets():
    train_cases = pd.DataFrame(
        {
            "target_category": ["News", "News", "Sports", "Sports"],
            "target_local_global": ["local"] * 4,
            "target_segment": ["News__local", "News__local", "Sports__local", "Sports__local"],
        }
    )
    eval_cases = train_cases.assign(valid_eval=[True, True, False, False])

    valid_only = diagnostics.train_eval_shift_table(train_cases, eval_cases, valid_only=True)
    everything = diagnostics.train_eval_shift_table(train_cases, eval_cases, valid_only=False)

    assert valid_only["dimension"].tolist() == [
        "target_category",
        "target_local_global",
        "target_segment",
    ]
    assert valid_only["eval_n"].tolist() == [2, 2, 2]
    # Valid evaluation targets are all News, training targets are half News.
    assert valid_only.loc[0, "tvd"] == pytest.approx(0.5)
    assert valid_only.loc[1, "tvd"] == pytest.approx(0.0)
    assert everything["jsd"].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
