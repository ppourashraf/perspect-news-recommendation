"""The training loop, specialist pre-training and the Meta-Fusion baseline."""

from __future__ import annotations

import datetime as dt
import re

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from perspect.models import (
    PersonaFeatureFusionModel,
    PerspectiveFusionModel,
    STAMPCL4SRec,
    STAMPRec,
    TransformerMaskedCL,
)
from perspect.sessions import SessionDataset, SessionSample, build_sessions_from_df, collate
from perspect.training import (
    build_meta_fusion_training_data,
    specialist_segments,
    train_meta_fusion,
    train_model,
    train_specialists,
)

NUM_ITEMS = 12
MASK = NUM_ITEMS + 1
EMB_DIM = 8
CPU = torch.device("cpu")
KEYS = ["News__local", "Sports__local"]


def toy_examples(n: int = 24) -> list[SessionSample]:
    """Three-click sequences whose last article is decided by the first one.

    All sequences have the same length, so batches need no padding. Two personas
    with three readers each, so persona batches always contain positives for CSPC.
    """
    return [
        SessionSample(
            seq=[1 + i % 4, 5 + i % 3, 9 + i % 4],
            user_id_raw=f"u{i % 6}",
            user_idx=i % 6,
            persona=i % 2,
            target_cat="News",
            target_loc="local",
            date=dt.date(2025, 3, 1 + i % 5),
        )
        for i in range(n)
    ]


def toy_loader(augment_views: bool = True) -> DataLoader:
    dataset = SessionDataset(toy_examples(), max_len=10, mask_token=MASK, augment_views=augment_views)
    return DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate)


def build_model(mode: str) -> torch.nn.Module:
    if mode == "ce":
        return STAMPRec(NUM_ITEMS, EMB_DIM)
    if mode == "cl4srec":
        return STAMPCL4SRec(NUM_ITEMS, EMB_DIM, proj_dim=EMB_DIM)
    if mode == "transformer":
        return TransformerMaskedCL(NUM_ITEMS, EMB_DIM, EMB_DIM, 10, 1, 2, 16, 0.1, MASK)
    if mode == "persona_feature":
        return PersonaFeatureFusionModel(NUM_ITEMS, EMB_DIM, KEYS, n_personas=2)
    return PerspectiveFusionModel(NUM_ITEMS, EMB_DIM, KEYS)


def logged_loss(output: str, name: str) -> float:
    """Read one loss term from the last epoch line printed by train_model()."""
    return float(re.findall(rf"{name}=([0-9.]+)", output)[-1])


@pytest.mark.parametrize("mode", ["ce", "cl4srec", "transformer", "simple_fusion", "csc", "cspc", "persona_feature"])
def test_one_epoch_updates_the_model_in_every_training_mode(mode, capsys):
    model = build_model(mode)
    before = [p.detach().clone() for p in model.parameters()]

    trained = train_model(model, toy_loader(), f"toy {mode}", CPU, epochs=1, lr=0.01, mode=mode)

    assert trained is model
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))
    output = capsys.readouterr().out
    assert "Ep1:" in output
    assert "3 batches" in output


@pytest.mark.parametrize(
    ("mode", "active"),
    [
        ("ce", set()),
        ("simple_fusion", set()),
        ("persona_feature", set()),
        ("cl4srec", {"CL"}),
        ("transformer", {"CL"}),
        ("csc", {"CSC"}),
        ("cspc", {"CSC", "CSPC"}),  # CSPC is trained on top of CSC
    ],
)
def test_each_mode_adds_exactly_its_own_contrastive_terms(mode, active, capsys):
    train_model(build_model(mode), toy_loader(), f"toy {mode}", CPU, epochs=1, lr=0.01, mode=mode)
    output = capsys.readouterr().out
    for term in ("CL", "CSC", "CSPC"):
        if term in active:
            assert logged_loss(output, term) > 0, f"{term} should contribute in mode {mode}"
        else:
            assert logged_loss(output, term) == 0, f"{term} should be off in mode {mode}"
    assert "skipped_cspc=0" in output


def test_training_learns_a_learnable_next_click_rule():
    def mean_cross_entropy(model: STAMPRec) -> float:
        model.eval()
        with torch.no_grad():
            batch = collate(list(SessionDataset(toy_examples(), 10, MASK)))
            return F.cross_entropy(model(batch)[0], batch["target"]).item()

    model = STAMPRec(NUM_ITEMS, EMB_DIM)
    before = mean_cross_entropy(model)
    train_model(model, toy_loader(augment_views=False), "toy", CPU, epochs=40, lr=0.05, mode="ce")
    assert mean_cross_entropy(model) < 0.2 * before


# ---------------------------------------------------------------------------
# Specialists
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def train_examples(sample):
    return build_sessions_from_df(sample.train, 2, 10, case_mode="prefix")


def specialist_kwargs(sample, batch_size: int) -> dict:
    return {
        "num_items": sample.num_items,
        "emb_dim": EMB_DIM,
        "mask_token": sample.num_items + 1,
        "max_len": 10,
        "batch_size": batch_size,
        "epochs": 1,
        "lr": 1e-3,
        "device": CPU,
        "seed": 0,
    }


def test_a_specialist_is_trained_only_for_slices_with_at_least_one_batch(sample, train_examples):
    sizes = {key: len(group) for key, group in specialist_segments(train_examples).items()}
    assert len(sizes) == 6  # three topics x two localities in the sample
    batch_size = sorted(sizes.values())[3]  # big enough to rule out the three smallest slices

    specialists = train_specialists(train_examples, **specialist_kwargs(sample, batch_size))

    expected = {key for key, size in sizes.items() if size >= batch_size}
    assert 0 < len(expected) < 6
    assert set(specialists) == expected
    assert all(isinstance(model, STAMPRec) for model in specialists.values())


def test_it_is_an_error_when_no_slice_is_large_enough(sample, train_examples):
    with pytest.raises(RuntimeError, match="No specialists were trained"):
        train_specialists(train_examples, **specialist_kwargs(sample, batch_size=10**6))


# ---------------------------------------------------------------------------
# Meta-Fusion baseline
# ---------------------------------------------------------------------------


@pytest.fixture
def untrained_specialists(sample) -> dict[str, STAMPRec]:
    return {key: STAMPRec(sample.num_items, EMB_DIM) for key in ["a", "b", "c"]}


def test_meta_fusion_examples_are_one_positive_and_nineteen_negatives(sample, train_examples, untrained_specialists):
    features, labels = build_meta_fusion_training_data(
        train_examples,
        sample.train_items,
        untrained_specialists,
        19,
        max_cases=6,
        seed=0,
        device=CPU,
    )
    assert features.shape == (6 * 20, 3)  # one row per candidate, one column per specialist
    assert labels.reshape(6, 20).sum(axis=1).tolist() == [1.0] * 6
    assert labels.reshape(6, 20)[:, -1].tolist() == [1.0] * 6


def test_meta_fusion_returns_a_scorer_over_the_specialists(sample, train_examples, untrained_specialists):
    scorer = train_meta_fusion(
        train_examples,
        sample.train_items,
        untrained_specialists,
        CPU,
        batch_size=16,
        epochs=1,
        lr=1e-3,
        seed=0,
        max_cases=5,
    )
    candidates = sorted(sample.train_items)[:7]
    scores = scorer.score_dict([candidates[0]], candidates)
    assert list(scores) == candidates
    assert all(isinstance(score, float) for score in scores.values())
