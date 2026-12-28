"""The evaluation protocol: fixed candidate sets, ranking metrics, significance tests."""

from __future__ import annotations

import datetime as dt
import math

import pandas as pd
import pytest
import torch
from scipy.stats import ttest_rel

from perspect.evaluation import evaluate_model, paired_ttests
from perspect.sessions import EvalCase, build_eval_cases

TRAIN_ITEMS = set(range(1, 31))


def clicks_in_test_period(sessions: dict[str, list[int]]) -> pd.DataFrame:
    """A test-period click log with one session per reader, given as article ids."""
    rows = []
    for user_idx, (user, articles) in enumerate(sessions.items()):
        for minute, article in enumerate(articles):
            rows.append(
                {
                    "user_id": user,
                    "date": dt.date(2025, 3, 11),
                    "timestamp": pd.Timestamp("2025-03-11 08:00") + pd.Timedelta(minutes=minute),
                    "aid": article,
                    "persona": user_idx + 1,
                    "user_idx": user_idx + 10,
                }
            )
    return pd.DataFrame(rows)


def build(sessions: dict[str, list[int]], mode: str = "prefix", max_len: int = 10):
    return build_eval_cases(
        clicks_in_test_period(sessions),
        TRAIN_ITEMS,
        n_negatives=5,
        max_len=max_len,
        seed=0,
        eval_case_mode=mode,
    )


def sample_cases(sample, mode: str = "prefix", seed: int = 1041, **kwargs):
    return build_eval_cases(sample.test, sample.train_items, 99, 10, seed, eval_case_mode=mode, **kwargs)


@pytest.fixture(scope="module")
def prefix_cases(sample):
    """Every evaluation case of the sample, as the quick-start run builds them."""
    return sample_cases(sample)


class ScoreByItemId:
    """A stand-in model that ranks candidates by article id, highest first."""

    def __init__(self):
        self.calls = []

    def score_dict(self, session, candidates, **kwargs):
        self.calls.append(kwargs)
        return {item: float(item) for item in candidates}


# ---------------------------------------------------------------------------
# Evaluation cases
# ---------------------------------------------------------------------------


def test_every_case_ranks_the_target_against_distinct_training_items(sample, prefix_cases):
    assert len(prefix_cases) == 952  # the number the quick-start run reports
    for case in prefix_cases:
        assert len(case.candidates) == 100
        assert len(set(case.candidates)) == 100
        assert case.target in case.candidates
        assert set(case.candidates) <= sample.train_items
        assert 1 <= len(case.inp) <= 10


def test_cases_are_fixed_by_the_seed(sample, prefix_cases):
    first, again, other = prefix_cases, sample_cases(sample), sample_cases(sample, seed=7)
    assert [c.candidates for c in first] == [c.candidates for c in again]
    assert [c.candidates for c in first] != [c.candidates for c in other]
    # The seed only changes the sampled negatives, never which clicks are evaluated.
    assert [(c.inp, c.target) for c in first] == [(c.inp, c.target) for c in other]


def test_last_mode_evaluates_only_the_final_click_of_each_session(sample, prefix_cases):
    last, prefix = sample_cases(sample, mode="last"), prefix_cases
    n_sessions = sample.test.groupby(["user_id", "date"]).ngroups
    assert len(last) == n_sessions
    assert len(prefix) > len(last)
    assert {(tuple(c.inp), c.target) for c in last} <= {(tuple(c.inp), c.target) for c in prefix}


def test_cases_can_be_subsampled(sample, prefix_cases):
    everything = {(tuple(c.inp), c.target) for c in prefix_cases}
    subset = sample_cases(sample, max_eval_cases=25)
    assert len(subset) == 25
    assert {(tuple(c.inp), c.target) for c in subset} <= everything


def test_targets_never_seen_in_training_are_not_evaluated():
    (case,) = build({"a": [1, 2, 99]})  # 99 is not a training article
    assert (case.inp, case.target) == ([1], 2)
    assert build({"a": [1, 2, 99]}, mode="last") == []


def test_cases_need_at_least_one_training_article_in_the_history():
    assert build({"b": [98, 5]}) == []
    # Once the history contains a known article the case counts, and the
    # unseen article stays in the input.
    (case,) = build({"c": [98, 5, 6]})
    assert (case.inp, case.target) == ([98, 5], 6)


def test_history_is_cut_to_the_most_recent_clicks():
    (case,) = build({"d": [1, 2, 3, 4, 5, 6]}, mode="last", max_len=3)
    assert (case.inp, case.target) == ([3, 4, 5], 6)


def test_single_click_sessions_give_no_case():
    assert build({"e": [4]}) == []


def test_cases_remember_the_reader_and_persona():
    (first, second) = build({"a": [1, 2], "b": [3, 4]})
    assert (first.persona, first.user_idx) == (1, 10)
    assert (second.persona, second.user_idx) == (2, 11)


def test_too_few_training_items_for_the_negatives_is_an_error():
    with pytest.raises(ValueError, match="Not enough train items"):
        build_eval_cases(clicks_in_test_period({"a": [1, 2]}), {1, 2, 3}, n_negatives=5, max_len=10, seed=0)


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def test_metrics_for_targets_ranked_first_third_and_last():
    cases = [
        EvalCase(inp=[1], target=5, candidates=[1, 2, 3, 4, 5], persona=2, user_idx=7),  # rank 1
        EvalCase(inp=[1], target=3, candidates=[5, 4, 3, 2, 1], persona=0, user_idx=8),  # rank 3
        EvalCase(inp=[1], target=1, candidates=[5, 4, 3, 2, 1], persona=1, user_idx=9),  # rank 5
    ]
    model = ScoreByItemId()
    device = torch.device("cpu")
    metrics, hits = evaluate_model(model, cases, [1, 2, 3, 5], device)

    # A target at rank 3 is a hit at k = 3 but not at k = 2.
    assert hits == {1: [1, 0, 0], 2: [1, 0, 0], 3: [1, 1, 0], 5: [1, 1, 1]}
    assert metrics["HR@1"] == pytest.approx(1 / 3)
    assert metrics["HR@2"] == pytest.approx(1 / 3)
    assert metrics["HR@3"] == pytest.approx(2 / 3)
    assert metrics["HR@5"] == pytest.approx(1.0)
    assert metrics["NDCG@1"] == pytest.approx(1 / 3)
    assert metrics["NDCG@2"] == pytest.approx(1 / 3)
    assert metrics["NDCG@3"] == pytest.approx((1 + 1 / math.log2(4)) / 3)
    assert metrics["NDCG@5"] == pytest.approx((1 + 1 / math.log2(4) + 1 / math.log2(6)) / 3)
    assert metrics["MRR"] == pytest.approx((1 + 1 / 3 + 1 / 5) / 3)

    # Every model is told which reader and persona it is scoring for.
    assert model.calls[0] == {"device": device, "persona": 2, "user_id": 7}


def test_a_model_that_does_not_score_the_target_gets_a_miss():
    class ForgetsTheTarget:
        def score_dict(self, session, candidates, **kwargs):
            return {item: 1.0 for item in candidates if item != 5}

    case = EvalCase(inp=[1], target=5, candidates=[1, 2, 3, 4, 5], persona=0, user_idx=0)
    metrics, hits = evaluate_model(ForgetsTheTarget(), [case], [1, 5], torch.device("cpu"))
    assert hits == {1: [0], 5: [0]}
    assert metrics == {"MRR": 0.0, "HR@1": 0.0, "NDCG@1": 0.0, "HR@5": 0.0, "NDCG@5": 0.0}


def test_metrics_of_no_cases_are_zero():
    metrics, hits = evaluate_model(ScoreByItemId(), [], [10], torch.device("cpu"))
    assert metrics == {"MRR": 0.0, "HR@10": 0.0, "NDCG@10": 0.0}
    assert hits == {10: []}


# ---------------------------------------------------------------------------
# Paired significance tests between models
# ---------------------------------------------------------------------------


def test_paired_ttests_compare_models_case_by_case():
    a = [1, 1, 0, 1, 0, 1, 1, 0]
    b = [0, 1, 0, 0, 0, 1, 0, 0]
    rows = paired_ttests({"A": {10: a}, "B": {10: b}, "Same as A": {10: a}}, [10])

    # A and its copy have identical hits, so that pair is skipped.
    assert [(r["model_a"], r["model_b"]) for r in rows] == [("A", "B"), ("B", "Same as A")]

    row = rows[0]
    t, p = ttest_rel(a, b)
    assert row["metric"] == "HR@10"
    assert (row["mean_a"], row["mean_b"]) == (5 / 8, 2 / 8)
    assert row["t"] == pytest.approx(t)
    assert row["p"] == pytest.approx(p)
    assert row["significant"] == (p < 0.05)
    assert row["direction"] == "A > B"
