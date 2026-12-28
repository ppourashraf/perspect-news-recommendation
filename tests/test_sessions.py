import datetime as dt
import inspect
import random

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from perspect.data import basic_preprocess_ids, split_by_date
from perspect.personas import fit_train_only_personas
from perspect.sessions import (
    GroupAwareSampler,
    SessionDataset,
    SessionSample,
    augment_sequence,
    build_eval_cases,
    build_sessions_from_df,
    collate,
    filter_singleton_labels_sessions,
    get_session_group_cols,
    pad_sequences,
)
from perspect.training import specialist_segments


def batch_of(*seqs):
    sessions = [SessionSample(list(s), "u", 0, 0, "Sports", "local", "2025-01-01") for s in seqs]
    ds = SessionDataset(sessions, max_len=10, mask_token=99)
    return [ds[i] for i in range(len(ds))]


def test_last_item_targets_are_each_sessions_own_last_article():
    out = collate(batch_of([1, 2, 3, 4], [7, 8]), target_mode="last-item")
    assert out["target"].tolist() == [4, 8]
    assert out["input"].tolist() == [[1, 2, 3], [7, 0, 0]]


def test_last_column_targets_are_the_last_column_of_the_padded_batch():
    out = collate(batch_of([1, 2, 3, 4], [7, 8]), target_mode="last-column")
    assert out["target"].tolist() == [4, 0]
    assert out["input"].tolist() == [[1, 2, 3], [7, 8, 0]]


def test_targets_come_from_the_last_column_unless_last_item_is_asked_for():
    out = collate(batch_of([1, 2, 3, 4], [7, 8]))
    assert out["target"].tolist() == [4, 0]
    assert out["input"].tolist() == [[1, 2, 3], [7, 8, 0]]


def test_unknown_target_mode_is_rejected():
    with pytest.raises(ValueError):
        collate(batch_of([1, 2]), target_mode="other")


@pytest.fixture
def split():
    clicks = pd.read_csv("sample_data/sample_clicks.csv")
    df, _, _ = basic_preprocess_ids(clicks, 2)
    train, test = split_by_date(df, 10, 3)
    return fit_train_only_personas(train, test, 3, 42)[:2]


def test_prefix_mode_makes_one_case_per_next_click(split):
    train, _ = split
    clicks_per_session = train.groupby(["user_id", "date"]).size()
    prefix = build_sessions_from_df(train, 2, 10, case_mode="prefix")
    last = build_sessions_from_df(train, 2, 10, case_mode="last")
    assert len(prefix) == (clicks_per_session - 1).sum()
    assert len(last) == len(clicks_per_session)


def test_evaluation_candidates(split):
    train, test = split
    train_items = set(train["aid"])
    cases = build_eval_cases(test, train_items, 99, 10, seed=1, eval_case_mode="prefix", max_eval_cases=100)
    assert len(cases) == 100
    for case in cases:
        assert len(set(case.candidates)) == 100
        assert case.target in case.candidates
        assert set(case.candidates) <= train_items


# ---------------------------------------------------------------------------
# More detailed checks. Most use the small hand-written reader logs from
# conftest.py, where every expected value can be worked out by hand.
# ---------------------------------------------------------------------------

MASK = 99

# In `two_reader_log`, reader u1 clicks articles 1, 2, 3, 4 and reader u2 clicks 5, 6
# (after ID mapping). The topics of u1's clicks alternate Sports, News, Sports, News;
# the first two are local and the last two non-local.


def sequences(examples: list[SessionSample]) -> list[list[int]]:
    return [e.seq for e in examples]


def example(persona: int = 0, user: int = 0, day: int = 1) -> SessionSample:
    return SessionSample(
        seq=[1, 2],
        user_id_raw=f"u{user}",
        user_idx=user,
        persona=persona,
        target_cat="News",
        target_loc="local",
        date=dt.date(2025, 3, day),
    )


def collate_item(seq: list[int], persona: int = 0, user: int = 0, **views: list[int]) -> dict:
    item = {
        "original": torch.tensor(seq),
        "persona": torch.tensor(persona),
        "user_id": torch.tensor(user),
    }
    item.update({name: torch.tensor(view) for name, view in views.items()})
    return item


# ---------------------------------------------------------------------------
# Sessions and training examples
# ---------------------------------------------------------------------------


def test_last_mode_gives_one_example_per_session(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="last")
    assert sequences(examples) == [[1, 2, 3, 4], [5, 6]]

    first = examples[0]
    assert (first.user_id_raw, first.user_idx, first.persona) == ("u1", 0, 0)
    assert (first.target_cat, first.target_loc) == ("News", "non-local")  # labels of article 4


def test_prefix_mode_gives_one_example_per_next_click(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="prefix")
    assert sequences(examples) == [[1, 2], [1, 2, 3], [1, 2, 3, 4], [5, 6]]
    # Each example carries the topic and locality of its own target article,
    # which is what assigns it to a specialist.
    assert [(e.target_cat, e.target_loc) for e in examples] == [
        ("News", "local"),
        ("Sports", "non-local"),
        ("News", "non-local"),
        ("Sports", "local"),
    ]


def test_prefix_mode_can_keep_only_the_last_prefixes_of_a_session(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="prefix", max_prefixes_per_session=2)
    assert sequences(examples) == [[1, 2, 3], [1, 2, 3, 4], [5, 6]]


def test_history_is_truncated_to_the_most_recent_clicks(two_reader_log):
    # max_len counts input clicks, so a sequence holds at most max_len + 1 articles.
    last = build_sessions_from_df(two_reader_log.df, 2, max_len=2, case_mode="last")
    prefix = build_sessions_from_df(two_reader_log.df, 2, max_len=2, case_mode="prefix")
    assert sequences(last) == [[2, 3, 4], [5, 6]]
    assert sequences(prefix) == [[1, 2], [1, 2, 3], [2, 3, 4], [5, 6]]


def test_examples_shorter_than_the_minimum_session_length_are_skipped(two_reader_log):
    last = build_sessions_from_df(two_reader_log.df, 3, 10, case_mode="last")
    prefix = build_sessions_from_df(two_reader_log.df, 3, 10, case_mode="prefix")
    assert sequences(last) == [[1, 2, 3, 4]]
    assert sequences(prefix) == [[1, 2, 3], [1, 2, 3, 4]]


def test_clicks_are_ordered_by_time_whatever_the_row_order(two_reader_log):
    shuffled = two_reader_log.df.sample(frac=1.0, random_state=1)
    examples = build_sessions_from_df(shuffled, 2, 10, case_mode="last")
    assert sequences(examples) == [[1, 2, 3, 4], [5, 6]]


def test_session_id_column_is_used_when_present(two_reader_log):
    df = two_reader_log.df.copy()
    df["session_id"] = ["s1", "s1", "s2", "s2", "s3", "s3"]

    by_session = build_sessions_from_df(df, 2, 10, case_mode="last")  # session_key="auto"
    assert sequences(by_session) == [[1, 2], [3, 4], [5, 6]]

    by_day = build_sessions_from_df(df, 2, 10, case_mode="last", session_key="user_day")
    assert sequences(by_day) == [[1, 2, 3, 4], [5, 6]]


def test_session_key_choices(two_reader_log):
    df = two_reader_log.df
    assert get_session_group_cols(df, "auto") == ["user_id", "date"]
    assert get_session_group_cols(df, "user_day") == ["user_id", "date"]
    assert get_session_group_cols(df.assign(session_id=1), "auto") == ["user_id", "session_id"]
    with pytest.raises(ValueError, match="session_id"):
        get_session_group_cols(df, "session_id")
    with pytest.raises(ValueError, match="Unknown session_key"):
        get_session_group_cols(df, "hourly")


def test_unknown_case_mode_is_rejected(two_reader_log):
    with pytest.raises(ValueError, match="Unknown case_mode"):
        build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="middle")


def test_examples_are_grouped_by_the_topic_and_locality_of_their_target(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="prefix")
    segments = specialist_segments(examples)
    assert {key: sequences(group) for key, group in segments.items()} == {
        "News__local": [[1, 2]],
        "Sports__non-local": [[1, 2, 3]],
        "News__non-local": [[1, 2, 3, 4]],
        "Sports__local": [[5, 6]],
    }


def test_labels_seen_on_a_single_day_are_dropped_before_persona_batching():
    examples = [
        example(persona=0, day=1),
        example(persona=0, day=2),
        example(persona=1, day=1),
        example(persona=1, day=1),
    ]
    kept = filter_singleton_labels_sessions(examples, "persona")
    assert [e.persona for e in kept] == [0, 0]


# ---------------------------------------------------------------------------
# Dataset and augmentation (CL4SRec-style views)
# ---------------------------------------------------------------------------


def test_dataset_item_holds_the_sequence_and_its_reader(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="last")
    item = SessionDataset(examples, max_len=10, mask_token=MASK)[1]
    assert set(item) == {"original", "persona", "user_id"}
    assert item["original"].tolist() == [5, 6]
    assert (item["persona"].item(), item["user_id"].item()) == (0, 1)


def test_augmented_views_are_built_from_the_input_clicks_only(two_reader_log):
    examples = build_sessions_from_df(two_reader_log.df, 2, 10, case_mode="last")
    dataset = SessionDataset(examples, max_len=10, mask_token=MASK, augment_views=True)
    for _ in range(50):
        item = dataset[0]  # sequence [1, 2, 3, 4]: inputs 1, 2, 3 and target 4
        for view in (item["view1"], item["view2"]):
            assert 1 <= len(view) <= 3
            assert set(view.tolist()) <= {1, 2, 3, MASK}


def test_augmentation_only_masks_crops_and_reorders():
    original = [10, 11, 12, 13, 14, 15, 16, 17]
    for _ in range(300):
        seq = original.copy()
        out = augment_sequence(seq, MASK)
        assert seq == original  # the caller's list is left alone
        assert 1 <= len(out) <= len(original)
        assert set(out) <= {*original, MASK}


def test_augmentation_probabilities_are_the_documented_ones():
    # docs/method.md quotes these numbers; they are not command-line options.
    defaults = inspect.signature(augment_sequence).parameters
    assert defaults["mask_prob"].default == 0.3
    assert defaults["crop_prob"].default == 0.2
    assert defaults["reorder_prob"].default == 0.2


def test_augmentation_switched_off_returns_the_sequence_unchanged():
    seq = [10, 11, 12, 13]
    assert augment_sequence(seq, MASK, mask_prob=0, crop_prob=0, reorder_prob=0) == seq


def test_masking_replaces_items_without_changing_the_length():
    out = augment_sequence([10, 11, 12, 13], MASK, mask_prob=1, crop_prob=0, reorder_prob=0)
    assert out == [MASK] * 4


def test_cropping_keeps_a_contiguous_run_of_at_least_60_percent():
    original = list(range(10, 20))
    for _ in range(100):
        out = augment_sequence(original, MASK, mask_prob=0, crop_prob=1, reorder_prob=0)
        assert 6 <= len(out) <= 10
        start = original.index(out[0])
        assert original[start : start + len(out)] == out


def test_reordering_shuffles_one_short_span_and_keeps_every_item():
    original = list(range(10, 20))
    for _ in range(100):
        out = augment_sequence(original, MASK, mask_prob=0, crop_prob=0, reorder_prob=1)
        assert sorted(out) == original
        moved = [i for i, (a, b) in enumerate(zip(original, out, strict=True)) if a != b]
        assert not moved or moved[-1] - moved[0] < 4  # the span is 40% of the sequence


def test_augmenting_an_empty_history_gives_a_single_mask_token():
    assert augment_sequence([], MASK) == [MASK]


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def test_padding_is_added_on_the_right():
    padded = pad_sequences([torch.tensor([1, 2]), torch.tensor([3])], 3)
    assert padded.tolist() == [[1, 2, 0], [3, 0, 0]]


@pytest.mark.parametrize("target_mode", ["last-column", "last-item"])
def test_both_target_modes_agree_when_all_sequences_have_the_same_length(target_mode):
    batch = collate(
        [collate_item([1, 2, 3], persona=1, user=4), collate_item([4, 5, 6], persona=2, user=5)],
        target_mode=target_mode,
    )
    assert batch["input"].tolist() == [[1, 2], [4, 5]]
    assert batch["target"].tolist() == [3, 6]
    assert batch["persona"].tolist() == [1, 2]
    assert batch["user_id"].tolist() == [4, 5]


def padding_target_share(sample, target_mode: str) -> float:
    """Share of training targets that are the padding index, for the batches of scripts/run_sample.sh."""
    examples = build_sessions_from_df(sample.train, 2, 10, case_mode="prefix")
    dataset = SessionDataset(examples, max_len=10, mask_token=sample.num_items + 1)

    def collate_fn(batch):
        return collate(batch, target_mode=target_mode)

    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    padding_targets = sum(int((batch["target"] == 0).sum()) for batch in loader)
    return padding_targets / len(examples)


def test_last_item_targets_are_never_the_padding_index(sample):
    assert padding_target_share(sample, "last-item") == 0.0


def test_collate_pads_augmented_views_to_the_input_length():
    batch = collate(
        [
            collate_item([1, 2, 3, 4], view1=[1, MASK], view2=[MASK]),
            collate_item([5, 6, 7, 8], view1=[5, 6, 7], view2=[6, 7]),
        ]
    )
    assert batch["view1"].tolist() == [[1, MASK, 0], [5, 6, 7]]
    assert batch["view2"].tolist() == [[MASK, 0, 0], [6, 7, 0]]


def test_collate_of_an_empty_batch_is_none():
    assert collate([]) is None


def test_persona_batches_are_made_of_same_persona_groups():
    examples = [example(persona=0)] * 10 + [example(persona=1)] * 9 + [example(persona=2)] * 3
    dataset = SessionDataset(examples, max_len=10, mask_token=MASK)
    sampler = GroupAwareSampler(dataset, "persona", batch_size=8, n_samples_per_group=4, seed=1)

    batches = list(sampler)
    assert len(batches) == len(sampler) == 2
    for batch in batches:
        assert len(batch) == 8
        for start in (0, 4):
            assert len({examples[i].persona for i in batch[start : start + 4]}) == 1

    used = [i for batch in batches for i in batch]
    assert len(set(used)) == 16
    # Persona 2 has only three examples, fewer than one group of four, so it is never sampled.
    assert all(examples[i].persona != 2 for i in used)


def test_persona_sampler_drops_an_incomplete_final_batch():
    examples = [example(persona=0)] * 10 + [example(persona=1)] * 9
    dataset = SessionDataset(examples, max_len=10, mask_token=MASK)
    sampler = GroupAwareSampler(dataset, "persona", batch_size=12, n_samples_per_group=4, seed=1)
    assert [len(batch) for batch in sampler] == [12]
    assert len(sampler) == 1


def test_persona_sampler_is_reproducible_and_can_group_by_reader():
    examples = [example(persona=p, user=u) for p in range(2) for u in range(3) for _ in range(4)]
    dataset = SessionDataset(examples, max_len=10, mask_token=MASK)

    def batches(label_key: str, seed: int) -> list[list[int]]:
        return list(GroupAwareSampler(dataset, label_key, 4, n_samples_per_group=4, seed=seed))

    assert batches("persona", seed=7) == batches("persona", seed=7)
    for batch in batches("user", seed=7):
        assert len({examples[i].user_idx for i in batch}) == 1


def test_augmentation_uses_the_global_random_seed():
    # Views are drawn from Python's `random`, which seed_all() seeds, so a seeded
    # run sees the same augmentations again.
    def draw() -> list[int]:
        random.seed(123)
        return augment_sequence(list(range(10, 30)), MASK)

    assert draw() == draw()
