"""Reading sessions, evaluation cases, datasets and batching."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


@dataclass
class SessionSample:
    seq: List[int]
    user_id_raw: str
    user_idx: int
    persona: int
    target_cat: str
    target_loc: str
    date: object


@dataclass
class EvalCase:
    inp: List[int]
    target: int
    candidates: List[int]
    persona: int
    user_idx: int


def get_session_group_cols(df: pd.DataFrame, session_key: str) -> List[str]:
    if session_key == "session_id" and "session_id" not in df.columns:
        raise ValueError("--session-key session_id was requested, but df has no session_id column.")
    if session_key == "session_id":
        return ["user_id", "session_id"]
    if session_key == "user_day":
        return ["user_id", "date"]
    if session_key != "auto":
        raise ValueError(f"Unknown session_key={session_key}")
    return ["user_id", "session_id"] if "session_id" in df.columns else ["user_id", "date"]


def build_sessions_from_df(
    df: pd.DataFrame,
    min_session_length: int,
    max_len: int,
    case_mode: str = "last",
    max_prefixes_per_session: int = 0,
    session_key: str = "auto",
) -> List[SessionSample]:
    sessions: List[SessionSample] = []
    group_cols = get_session_group_cols(df, session_key)
    sort_cols = [c for c in group_cols + ["timestamp"] if c in df.columns]
    grouped = df.sort_values(sort_cols).groupby(group_cols, sort=False)
    for group_key, g in grouped:
        if len(g) < min_session_length:
            continue
        items = g["aid"].astype(int).tolist()
        target_positions = [len(items) - 1] if case_mode == "last" else list(range(1, len(items)))
        if case_mode == "prefix" and max_prefixes_per_session and max_prefixes_per_session > 0:
            target_positions = target_positions[-max_prefixes_per_session:]
        if case_mode not in {"last", "prefix"}:
            raise ValueError(f"Unknown case_mode={case_mode}")
        session_date = g["date"].iloc[0] if "date" in g.columns else group_key
        uid_raw = g["user_id"].iloc[0]
        for t in target_positions:
            seq = items[: t + 1][-(max_len + 1) :]
            if len(seq) < min_session_length:
                continue
            target_row = g.iloc[t]
            sessions.append(
                SessionSample(
                    seq=seq,
                    user_id_raw=str(uid_raw),
                    user_idx=int(target_row["user_idx"]),
                    persona=int(target_row["persona"]),
                    target_cat=str(target_row["category"]),
                    target_loc=str(target_row["local_global"]),
                    date=session_date,
                )
            )
    return sessions


def filter_singleton_labels_sessions(sessions: List[SessionSample], label: str) -> List[SessionSample]:
    date_sets = defaultdict(set)
    for s in sessions:
        key = s.persona if label == "persona" else s.user_id_raw
        date_sets[key].add(s.date)
    valid = {k for k, dates in date_sets.items() if len(dates) > 1}
    kept = []
    for s in sessions:
        key = s.persona if label == "persona" else s.user_id_raw
        if key in valid:
            kept.append(s)
    removed = len(sessions) - len(kept)
    if removed:
        print(f"Dropping {removed} sessions with singleton {label}.")
    return kept


def build_eval_cases(
    test_df: pd.DataFrame,
    train_items: set,
    n_negatives: int,
    max_len: int,
    seed: int,
    eval_case_mode: str = "last",
    max_eval_cases: int = 0,
    session_key: str = "auto",
) -> List[EvalCase]:
    rng = np.random.default_rng(seed)
    train_items = set(train_items)
    train_items_arr = np.array(sorted(train_items), dtype=np.int64)
    if len(train_items_arr) <= n_negatives:
        raise ValueError(
            f"Not enough train items for {n_negatives} negatives. Only {len(train_items_arr)} train items available."
        )
    group_cols = get_session_group_cols(test_df, session_key)
    sort_cols = [c for c in group_cols + ["timestamp"] if c in test_df.columns]
    grouped = test_df.sort_values(sort_cols).groupby(group_cols, sort=False)
    cases = []
    invalid_target_not_train = 0
    invalid_no_train_context = 0
    for _, g in grouped:
        items = g["aid"].astype(int).tolist()
        if len(items) < 2:
            continue
        if eval_case_mode == "last":
            target_positions = [len(items) - 1]
        elif eval_case_mode == "prefix":
            target_positions = list(range(1, len(items)))
        else:
            raise ValueError(f"Unknown eval_case_mode={eval_case_mode}")
        for t in target_positions:
            target = items[t]
            inp = items[:t][-max_len:]
            if target not in train_items:
                invalid_target_not_train += 1
                continue
            if not any(x in train_items for x in inp):
                invalid_no_train_context += 1
                continue
            negs = set()
            while len(negs) < n_negatives:
                draw = int(rng.choice(train_items_arr))
                if draw != target:
                    negs.add(draw)
            candidates = list(negs) + [target]
            rng.shuffle(candidates)
            row = g.iloc[t]
            cases.append(
                EvalCase(
                    inp=inp,
                    target=target,
                    candidates=candidates,
                    persona=int(row["persona"]),
                    user_idx=int(row["user_idx"]),
                )
            )
    if max_eval_cases and max_eval_cases > 0 and len(cases) > max_eval_cases:
        idx = rng.choice(len(cases), size=max_eval_cases, replace=False)
        cases = [cases[int(i)] for i in idx]
    print(
        f"Built {len(cases)} fixed evaluation cases with {n_negatives} negatives each. "
        f"eval_case_mode={eval_case_mode}. "
        f"invalid_target_not_train={invalid_target_not_train}, "
        f"invalid_no_train_context={invalid_no_train_context}"
    )
    return cases


def augment_sequence(
    seq: List[int], mask_token: int, mask_prob: float = 0.3, crop_prob: float = 0.2, reorder_prob: float = 0.2
) -> List[int]:
    """CL4SRec-style simple augmentations: mask, crop, reorder."""
    if not seq:
        return [mask_token]
    out = seq.copy()
    # random crop
    if len(out) > 2 and random.random() < crop_prob:
        crop_len = max(1, int(round(len(out) * random.uniform(0.6, 1.0))))
        start = random.randint(0, len(out) - crop_len)
        out = out[start : start + crop_len]
    # local reorder
    if len(out) > 2 and random.random() < reorder_prob:
        span = max(2, int(round(len(out) * 0.4)))
        start = random.randint(0, max(0, len(out) - span))
        sub = out[start : start + span]
        random.shuffle(sub)
        out[start : start + span] = sub
    # masking
    if len(out) > 0:
        for i in range(len(out)):
            if random.random() < mask_prob:
                out[i] = mask_token
    return out or [mask_token]


class SessionDataset(Dataset):
    def __init__(self, sessions: List[SessionSample], max_len: int, mask_token: int, augment_views: bool = False):
        self.sessions = sessions
        self.max_len = max_len
        self.mask_token = mask_token
        self.augment_views = augment_views

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.sessions[idx]
        items = s.seq[-(self.max_len + 1) :]
        sample = {
            "original": torch.tensor(items, dtype=torch.long),
            "persona": torch.tensor(s.persona, dtype=torch.long),
            "user_id": torch.tensor(s.user_idx, dtype=torch.long),
        }
        if self.augment_views:
            inp = items[:-1]
            sample["view1"] = torch.tensor(augment_sequence(inp.copy(), self.mask_token), dtype=torch.long)
            sample["view2"] = torch.tensor(augment_sequence(inp.copy(), self.mask_token), dtype=torch.long)
        return sample


class GroupAwareSampler(Sampler[List[int]]):
    """Batches where each label has at least n_samples_per_group samples."""

    def __init__(self, ds: SessionDataset, label_key: str, batch_size: int, n_samples_per_group: int, seed: int):
        self.batch_size = batch_size
        self.grp = n_samples_per_group
        rng = random.Random(seed)
        label2idx = defaultdict(list)
        for i, s in enumerate(ds.sessions):
            label = s.persona if label_key == "persona" else s.user_idx
            label2idx[label].append(i)
        groups = []
        for idxs in label2idx.values():
            if len(idxs) >= n_samples_per_group:
                rng.shuffle(idxs)
                for k in range(0, len(idxs) - n_samples_per_group + 1, n_samples_per_group):
                    groups.append(idxs[k : k + n_samples_per_group])
        rng.shuffle(groups)
        self.all_idx = [i for g in groups for i in g]

    def __iter__(self):
        for i in range(0, len(self.all_idx), self.batch_size):
            batch = self.all_idx[i : i + self.batch_size]
            if len(batch) == self.batch_size:
                yield batch

    def __len__(self) -> int:
        return len(self.all_idx) // self.batch_size


def pad_sequences(seqs: List[torch.Tensor], L: int) -> torch.Tensor:
    return torch.stack([torch.cat([s, s.new_zeros(L - len(s))]) for s in seqs])


def collate(
    batch: List[Dict[str, torch.Tensor]], target_mode: str = "last-column"
) -> Optional[Dict[str, torch.Tensor]]:
    """Pad a batch and split each session into input clicks and a target click.

    target_mode="last-column" (the default) takes the target from the last
    column of the padded batch and the input from the columns before it, as
    the original scripts do.
    target_mode="last-item" takes each session's own last article as the
    target and the articles before it as the input.
    """
    if not batch:
        return None
    seqs = [b["original"] for b in batch]
    max_L = max(len(s) for s in seqs)
    original = pad_sequences(seqs, max_L)
    if target_mode == "last-column":
        inp = original[:, :-1]
        tgt = original[:, -1]
    elif target_mode == "last-item":
        rows = torch.arange(len(seqs))
        last = torch.tensor([len(s) - 1 for s in seqs])
        tgt = original[rows, last]
        inp = original.clone()
        inp[rows, last] = 0
        inp = inp[:, :-1]
    else:
        raise ValueError(f"Unknown target_mode={target_mode}")
    out = {
        "original": original,
        "input": inp,
        "target": tgt,
        "persona": torch.stack([b["persona"] for b in batch]),
        "user_id": torch.stack([b["user_id"] for b in batch]),
    }
    for v in ["view1", "view2"]:
        if v in batch[0]:
            out[v] = pad_sequences([b[v] for b in batch], max_L - 1)
    return out
