#!/usr/bin/env python3
"""
PerSpect corrected experiment script.

What this script fixes relative to the earlier notebook/code:
  1) Personas for CSPC are fit from TRAINING behavior only with KMeans.
  2) Evaluation candidates are fixed once and reused for every model.
  3) Specialists are trained on session prefixes whose TARGET item belongs to a
     category-locality slice.
  4) Simple Fusion, CSC, and CSPC initialize their specialist encoders from the
     pretrained specialists, then train a learnable fusion layer.
  5) CSC uses the paper's ordered-pair InfoNCE loss across all specialist pairs.
  6) CSPC uses same-persona positives from OTHER users under another specialist
     view. By default, CSPC is CE + lambda_csc * L_CSC + lambda_cspc * L_CSPC.

Example synthetic run:
  python perspect_exact_csc_cspc.py --dataset synthetic --out-prefix synthetic_exact \
      --epochs 5 --specialist-epochs 5 --batch-size 128 --device cuda

Example EB-NeRD-style CSV run:
  python perspect_exact_csc_cspc.py --dataset csv --csv-path /path/to/all_common_users.csv \
      --out-prefix ebnerd_exact --epochs 5 --specialist-epochs 5 --batch-size 128 --device cuda

Expected CSV columns for --dataset csv:
  user_id, article_id, timestamp, category
Optional but recommended:
  local_global   # values such as local / non-local

Notes:
  - For a clean paper table, run at least 3 seeds:
      --seeds 42 43 44
  - To test contrastive weights quickly, run fewer epochs first and vary:
      --lambda-csc, --lambda-cspc, --temperature, --lambda-cl
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import ttest_rel
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset, Sampler


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("Requested CUDA but CUDA is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def safe_float(x):
    if isinstance(x, np.generic):
        return x.item()
    return float(x)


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


# -----------------------------------------------------------------------------
# Data generation/loading
# -----------------------------------------------------------------------------


def get_synthetic_source_proportions() -> Tuple[Dict[str, float], pd.DataFrame]:
    categories = ["Sports", "News", "Life and Culture"]
    item_props = {"Sports": 0.15, "News": 0.65, "Life and Culture": 0.20}
    local_props = pd.DataFrame(
        {
            "local": {"Sports": 0.82, "News": 0.75, "Life and Culture": 0.58},
            "non-local": {"Sports": 0.18, "News": 0.25, "Life and Culture": 0.42},
        }
    )
    local_props = local_props.loc[categories]
    return item_props, local_props


def make_synthetic_df(
    n_users: int,
    n_items: int,
    n_sessions: int,
    n_train_days: int,
    n_test_days: int,
    max_len: int,
    min_session_length: int,
    seed: int,
) -> pd.DataFrame:
    """Synthetic data with hidden user types, but hidden types are NOT used as personas."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    print("Generating synthetic dataset with user personas...")

    categories = ["Sports", "News", "Life and Culture"]
    locality_labels = ["local", "non-local"]
    item_props, local_props = get_synthetic_source_proportions()

    # Item catalog
    cat_counts = {cat: int(round(item_props[cat] * n_items)) for cat in categories}
    while sum(cat_counts.values()) < n_items:
        for cat in sorted(categories, key=lambda c: -item_props[c]):
            cat_counts[cat] += 1
            if sum(cat_counts.values()) == n_items:
                break
    while sum(cat_counts.values()) > n_items:
        for cat in sorted(categories, key=lambda c: item_props[c]):
            if cat_counts[cat] > 1:
                cat_counts[cat] -= 1
            if sum(cat_counts.values()) == n_items:
                break

    item_rows = []
    aid = 1
    for cat in categories:
        probs = local_props.loc[cat, locality_labels].values.astype(float)
        probs = probs / probs.sum()
        for _ in range(cat_counts[cat]):
            loc = rng.choice(locality_labels, p=probs)
            item_rows.append({"article_id": aid, "category": cat, "local_global": loc})
            aid += 1
    item_df = pd.DataFrame(item_rows)

    # User hidden preferences. These true labels are only used to generate data.
    users = [f"U{u+1}" for u in range(n_users)]
    true_personas = (
        ["local_loyalist"] * int(n_users * 0.4)
        + ["globalist"] * int(n_users * 0.3)
        + ["general_browser"] * (n_users - int(n_users * 0.4) - int(n_users * 0.3))
    )
    rng.shuffle(true_personas)
    user_prefs = {}
    for u, tp in zip(users, true_personas):
        pref_cat = rng.choice(categories)
        if tp == "local_loyalist":
            pref_loc, strength = "local", 0.95
        elif tp == "globalist":
            pref_loc, strength = "non-local", 0.95
        else:
            pref_loc, strength = rng.choice(locality_labels), 0.75
        user_prefs[u] = {
            "true_persona": tp,
            "pref_cat": pref_cat,
            "pref_loc": pref_loc,
            "strength": strength,
        }

    date_pool = pd.date_range("2023-01-01", periods=n_train_days + n_test_days).date
    rows = []
    for _ in range(n_sessions):
        u = rng.choice(users)
        info = user_prefs[u]
        if rng.random() < info["strength"]:
            cat, loc = info["pref_cat"], info["pref_loc"]
        else:
            cat, loc = rng.choice(categories), rng.choice(locality_labels)
        pool = item_df[(item_df.category == cat) & (item_df.local_global == loc)].article_id.values
        if len(pool) == 0:
            pool = item_df.article_id.values
        sess_len = int(rng.integers(min_session_length, max_len + 1))
        items = rng.choice(pool, size=sess_len, replace=(len(pool) < sess_len))
        base_ts = pd.Timestamp(rng.choice(date_pool)) + timedelta(hours=int(rng.integers(6, 22)))
        for idx, item in enumerate(items):
            item_info = item_df.loc[item_df.article_id == item].iloc[0]
            rows.append(
                {
                    "user_id": u,
                    "article_id": int(item),
                    "timestamp": base_ts + timedelta(minutes=idx * 5),
                    "category": item_info["category"],
                    "local_global": item_info["local_global"],
                    "true_persona_generator": info["true_persona"],
                }
            )

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_csv_df(csv_path: str, top_categories: int = 10) -> pd.DataFrame:
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"user_id", "article_id", "timestamp", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if "local_global" not in df.columns:
        print("Warning: local_global not found. Using dummy locality for all items.")
        df["local_global"] = "dummy"
    # Keep top categories, as in the original EB-NeRD script.
    if top_categories and top_categories > 0:
        top = df["category"].value_counts().nlargest(top_categories).index
        df = df[df["category"].isin(top)].copy()
    return df


def basic_preprocess_ids(df: pd.DataFrame, min_session_length: int) -> Tuple[pd.DataFrame, Dict, Dict]:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    # Remove user-date groups with fewer than min clicks.
    g = df.groupby(["user_id", "date"]).size()
    valid = g[g >= min_session_length].index.to_frame(index=False)
    df = df.merge(valid, on=["user_id", "date"], how="inner")

    # Stable-ish mappings after filtering.
    user2idx = {u: i for i, u in enumerate(df["user_id"].astype(str).unique())}
    item2idx = {a: i + 1 for i, a in enumerate(df["article_id"].unique())}  # 0 = padding
    df["user_id"] = df["user_id"].astype(str)
    df["user_idx"] = df["user_id"].map(user2idx).astype(int)
    df["aid"] = df["article_id"].map(item2idx).astype(int)
    df["category"] = df["category"].astype(str)
    df["local_global"] = df["local_global"].astype(str)
    return df, item2idx, user2idx


def split_by_date(df: pd.DataFrame, n_train_days: int, n_test_days: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(df["date"].unique())
    if len(dates) < n_train_days + 1:
        raise ValueError(f"Not enough dates. Found {len(dates)}, need at least {n_train_days + 1}.")
    train_dates = dates[:n_train_days]
    test_dates = dates[n_train_days : n_train_days + n_test_days]
    train = df[df["date"].isin(train_dates)].copy()
    test = df[df["date"].isin(test_dates)].copy()
    print(f"Date split: train={len(train_dates)} days, test={len(test_dates)} days")
    print(f"Rows: train={len(train):,}, test={len(test):,}")
    return train, test


# -----------------------------------------------------------------------------
# Personas: train-only KMeans
# -----------------------------------------------------------------------------


def user_behavior_features(
    df: pd.DataFrame,
    categories: Sequence[str],
    localities: Sequence[str],
    include_cat_loc: bool = True,
) -> pd.DataFrame:
    """Build user features from the given df. Use only train df when fitting personas."""
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["user_id"] = df["user_id"].astype(str)

    pieces = []

    # Local ratio features.
    if "local_global" in df.columns:
        loc_dum = pd.get_dummies(df["local_global"], prefix="loc")
        loc_dum["user_id"] = df["user_id"].values
        loc_feat = loc_dum.groupby("user_id").mean()
        pieces.append(loc_feat)

    # Category distribution.
    cat_dum = pd.get_dummies(df["category"], prefix="cat")
    cat_dum["user_id"] = df["user_id"].values
    cat_feat = cat_dum.groupby("user_id").mean()
    pieces.append(cat_feat)

    # Category-locality distribution, useful for personas in this paper.
    if include_cat_loc and "local_global" in df.columns:
        tmp = df["category"].astype(str) + "__" + df["local_global"].astype(str)
        cl_dum = pd.get_dummies(tmp, prefix="cl")
        cl_dum["user_id"] = df["user_id"].values
        cl_feat = cl_dum.groupby("user_id").mean()
        pieces.append(cl_feat)

    feat = pd.concat(pieces, axis=1).fillna(0.0)

    # Ensure consistent columns for categories/localities even if absent.
    desired_cols = []
    for loc in localities:
        desired_cols.append(f"loc_{loc}")
    for cat in categories:
        desired_cols.append(f"cat_{cat}")
    if include_cat_loc:
        for cat in categories:
            for loc in localities:
                desired_cols.append(f"cl_{cat}__{loc}")
    for col in desired_cols:
        if col not in feat.columns:
            feat[col] = 0.0
    # Put desired columns first, keep any extra stable sorted columns after.
    extra = sorted([c for c in feat.columns if c not in desired_cols])
    return feat[desired_cols + extra]


def fit_train_only_personas(
    train: pd.DataFrame,
    test: pd.DataFrame,
    n_personas: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Fit KMeans on train behavior only. Test users get their train-fitted persona."""
    train = train.copy()
    test = test.copy()
    categories = sorted(train["category"].astype(str).unique().tolist())
    localities = sorted(train["local_global"].astype(str).unique().tolist())

    feat_train = user_behavior_features(train, categories, localities, include_cat_loc=True)
    if feat_train.empty:
        raise ValueError("Cannot fit personas: empty train feature table.")

    n_clusters = min(n_personas, len(feat_train))
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(feat_train.values)
    user_to_persona = {u: int(p) for u, p in zip(feat_train.index.astype(str), labels)}
    majority = int(pd.Series(labels).mode().iloc[0])

    train["persona"] = train["user_id"].astype(str).map(user_to_persona).fillna(majority).astype(int)
    # Important: do NOT build test personas from test behavior. Assign by training history only.
    test["persona"] = test["user_id"].astype(str).map(user_to_persona).fillna(majority).astype(int)

    print(f"Fitted {n_clusters} train-only personas. Majority fallback persona={majority}.")
    meta = {
        "n_clusters": n_clusters,
        "majority_persona": majority,
        "feature_columns": feat_train.columns.tolist(),
        "cluster_counts": pd.Series(labels).value_counts().sort_index().to_dict(),
    }
    return train, test, meta


def print_label_stats(train_sessions: List[SessionSample]) -> None:
    per_dates = defaultdict(set)
    usr_dates = defaultdict(set)
    for s in train_sessions:
        per_dates[s.persona].add(s.date)
        usr_dates[s.user_id_raw].add(s.date)
    per_cnt = pd.Series({k: len(v) for k, v in per_dates.items()})
    usr_cnt = pd.Series({k: len(v) for k, v in usr_dates.items()})
    print("\nLabel statistics (train split)")
    print("--------------------------------")
    print(
        f"Personas (#labels={len(per_cnt)})   : median sessions={int(per_cnt.median())}, "
        f"singletons={int((per_cnt == 1).sum())}"
    )
    print(
        f"Users    (#labels={len(usr_cnt)})   : median sessions={int(usr_cnt.median())}, "
        f"singletons={int((usr_cnt == 1).sum())}"
    )


# -----------------------------------------------------------------------------
# Session building and datasets
# -----------------------------------------------------------------------------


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


def augment_sequence(seq: List[int], mask_token: int, mask_prob: float = 0.3, crop_prob: float = 0.2, reorder_prob: float = 0.2) -> List[int]:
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


def collate(batch: List[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    if not batch:
        return None
    seqs = [b["original"] for b in batch]
    max_L = max(len(s) for s in seqs)
    original = pad_sequences(seqs, max_L)
    inp = original[:, :-1]
    tgt = original[:, -1]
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


# -----------------------------------------------------------------------------
# Evaluation cases
# -----------------------------------------------------------------------------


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
            f"Not enough train items for {n_negatives} negatives. "
            f"Only {len(train_items_arr)} train items available."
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


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------


class STAMPEncoder(nn.Module):
    def __init__(self, num_items: int, emb_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 2, emb_dim, padding_idx=0)
        self.W_s = nn.Linear(emb_dim, emb_dim)
        self.W_l = nn.Linear(emb_dim, emb_dim)

    @property
    def out_dim(self) -> int:
        return self.embedding.embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        if x.size(1) == 0:
            return torch.zeros(B, self.out_dim, device=x.device)
        emb = self.embedding(x)
        mask = (x != 0).float().unsqueeze(-1)
        denom = mask.sum(1).clamp_min(1.0)
        M_s = (emb * mask).sum(1) / denom
        lengths = (x != 0).sum(1)
        last_idx = (lengths - 1).clamp_min(0)
        last_emb = emb[torch.arange(B, device=x.device), last_idx]
        return torch.tanh(self.W_s(M_s)) + torch.tanh(self.W_l(last_emb))


class STAMPRec(nn.Module):
    def __init__(self, num_items: int, emb_dim: int):
        super().__init__()
        self.encoder = STAMPEncoder(num_items, emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)

    def forward(self, batch: Dict[str, torch.Tensor], **kwargs):
        emb = self.encoder(batch["input"])
        return (self.classifier(emb),)

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.encoder(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class STAMPCL4SRec(nn.Module):
    def __init__(self, num_items: int, emb_dim: int, proj_dim: int):
        super().__init__()
        self.encoder = STAMPEncoder(num_items, emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)
        self.proj = nn.Linear(emb_dim, proj_dim)

    def forward(self, batch: Dict[str, torch.Tensor], compute_contrastive: bool = True, **kwargs):
        emb = self.encoder(batch["input"])
        logits = self.classifier(emb)
        if not compute_contrastive:
            return (logits,)
        z1 = self.proj(self.encoder(batch["view1"]))
        z2 = self.proj(self.encoder(batch["view2"]))
        return logits, z1, z2

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.encoder(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class TransformerMaskedCL(nn.Module):
    def __init__(
        self,
        num_items: int,
        emb_dim: int,
        proj_dim: int,
        max_len: int,
        n_layers: int,
        n_heads: int,
        hidden_dim: int,
        dropout: float,
        mask_token_id: int,
    ):
        super().__init__()
        self.mask_token_id = mask_token_id
        self.item_embedding = nn.Embedding(num_items + 2, emb_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len + 1, emb_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.classifier = nn.Linear(emb_dim, num_items + 1)
        self.masked_predict = nn.Linear(emb_dim, num_items + 1)
        self.proj = nn.Linear(emb_dim, proj_dim)

    def session_emb(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        if L == 0:
            return torch.zeros(B, self.item_embedding.embedding_dim, device=x.device)
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.item_embedding(x) + self.pos_embedding(pos)
        h = self.encoder(h, src_key_padding_mask=(x == 0))
        lengths = (x != 0).sum(1)
        last_idx = (lengths - 1).clamp_min(0)
        return h[torch.arange(B, device=x.device), last_idx]

    def forward(self, batch: Dict[str, torch.Tensor], compute_contrastive: bool = True, **kwargs):
        emb = self.session_emb(batch["input"])
        logits = self.classifier(emb)
        if not compute_contrastive:
            return (logits,)
        z1 = self.proj(self.session_emb(batch["view1"]))
        z2 = self.proj(self.session_emb(batch["view2"]))
        masked_x = batch["input"].clone()
        mask_pos = (masked_x != 0) & (torch.rand_like(masked_x.float()) < 0.15)
        masked_x[mask_pos] = self.mask_token_id
        masked_logits = self.masked_predict(self.session_emb(masked_x))
        return logits, z1, z2, masked_logits

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.session_emb(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class GatedFusionLayer(nn.Module):
    def __init__(self, n_views: int, emb_dim: int):
        super().__init__()
        self.n_views = n_views
        self.emb_dim = emb_dim
        self.gate = nn.Linear(n_views * emb_dim, n_views)
        self.fusion = nn.Linear(n_views * emb_dim, emb_dim)

    def forward(self, sub_embs: torch.Tensor) -> torch.Tensor:
        # sub_embs: (B, M, D)
        B, M, D = sub_embs.shape
        concat = sub_embs.reshape(B, M * D)
        gates = torch.sigmoid(self.gate(concat)).unsqueeze(-1)
        gated = (sub_embs * gates).reshape(B, M * D)
        return self.fusion(gated)


class PerspectiveFusionModel(nn.Module):
    def __init__(self, num_items: int, emb_dim: int, specialist_keys: List[str], pretrained: Optional[Dict[str, STAMPRec]] = None):
        super().__init__()
        self.specialist_keys = specialist_keys
        self.encoders = nn.ModuleDict()
        for key in specialist_keys:
            enc = STAMPEncoder(num_items, emb_dim)
            if pretrained is not None and key in pretrained:
                enc.load_state_dict(copy.deepcopy(pretrained[key].encoder.state_dict()))
            self.encoders[key] = enc
        self.fusion = GatedFusionLayer(len(specialist_keys), emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)

    def all_sub_embs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.encoders[k](x) for k in self.specialist_keys], dim=1)

    def fused_emb(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.all_sub_embs(x))

    def forward(self, batch: Dict[str, torch.Tensor], return_sub_embs: bool = False, **kwargs):
        sub = self.all_sub_embs(batch["input"])
        fused = self.fusion(sub)
        logits = self.classifier(fused)
        if return_sub_embs:
            return logits, sub
        return (logits,)

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            logits = self.classifier(self.fused_emb(x)).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class PersonaFeatureFusionModel(PerspectiveFusionModel):
    def __init__(self, num_items: int, emb_dim: int, specialist_keys: List[str], n_personas: int, pretrained=None):
        super().__init__(num_items, emb_dim, specialist_keys, pretrained=pretrained)
        self.persona_embedding = nn.Embedding(n_personas, emb_dim)
        self.classifier = nn.Linear(emb_dim * 2, num_items + 1)

    def forward(self, batch: Dict[str, torch.Tensor], return_sub_embs: bool = False, **kwargs):
        sub = self.all_sub_embs(batch["input"])
        fused = self.fusion(sub)
        p = self.persona_embedding(batch["persona"])
        logits = self.classifier(torch.cat([fused, p], dim=1))
        if return_sub_embs:
            return logits, sub
        return (logits,)

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, persona=None, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            if persona is None:
                persona = 0
            p = torch.tensor([int(persona)], dtype=torch.long, device=device)
            fused = self.fused_emb(x)
            logits = self.classifier(torch.cat([fused, self.persona_embedding(p)], dim=1)).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class FusionMLP(nn.Module):
    def __init__(self, n_experts: int, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_experts, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MetaFusionWrapper:
    def __init__(self, experts: Dict[str, STAMPRec], fusion_mlp: FusionMLP, device: torch.device):
        self.experts = experts
        self.fusion_mlp = fusion_mlp
        self.device = device

    def score_dict(self, session: List[int], candidates: List[int], **kwargs) -> Dict[int, float]:
        self.fusion_mlp.eval()
        feats = []
        for item in candidates:
            row = [ex.score_dict(session, [item], self.device).get(item, 0.0) for ex in self.experts.values()]
            feats.append(row)
        X = torch.tensor(feats, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.fusion_mlp(X).detach().cpu().numpy()
        return {item: float(score) for item, score in zip(candidates, scores)}


class EnsembleWrapper:
    def __init__(self, experts: Dict[str, STAMPRec], device: torch.device):
        self.experts = experts
        self.device = device

    def score_dict(self, session: List[int], candidates: List[int], **kwargs) -> Dict[int, float]:
        final = Counter()
        for ex in self.experts.values():
            sc = ex.score_dict(session, candidates, self.device)
            for item, score in sc.items():
                final[item] += score
        n = max(1, len(self.experts))
        return {item: final[item] / n for item in candidates}


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    B = z1.size(0)
    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)
    reps = torch.cat([z1, z2], dim=0)
    sim = reps @ reps.T / temperature
    diag = torch.eye(2 * B, dtype=torch.bool, device=z1.device)
    sim = sim.masked_fill(diag, -1e9)
    labels = torch.arange(B, device=z1.device)
    labels = torch.cat([labels + B, labels], dim=0)
    return F.cross_entropy(sim, labels)


def pairwise_csc_loss(sub_embs: torch.Tensor, temperature: float) -> torch.Tensor:
    """Exact paper-style ordered specialist pair InfoNCE.

    sub_embs: (B, M, D)
    For every ordered pair (m, m') m != m', anchor z_i^m must classify
    positive z_i^{m'} among z_j^{m'} for all j in the batch.
    """
    B, M, D = sub_embs.shape
    if B < 2 or M < 2:
        return torch.tensor(0.0, device=sub_embs.device)
    z = F.normalize(sub_embs, p=2, dim=-1)
    labels = torch.arange(B, device=sub_embs.device)
    losses = []
    for m in range(M):
        anchor = z[:, m, :]
        for mp in range(M):
            if m == mp:
                continue
            other = z[:, mp, :]
            logits = anchor @ other.T / temperature
            losses.append(F.cross_entropy(logits, labels))
    return torch.stack(losses).mean()


def pairwise_cspc_loss(
    sub_embs: torch.Tensor,
    personas: torch.Tensor,
    user_ids: torch.Tensor,
    temperature: float,
) -> Optional[torch.Tensor]:
    """Paper-style persona positives across ordered specialist pairs.

    Anchor: z_i^m
    Positives: z_j^{m'} where j != i, user_j != user_i, persona_j == persona_i.
    Denominator: all z_k^{m'} in the batch.
    """
    B, M, D = sub_embs.shape
    if B < 2 or M < 2:
        return None
    z = F.normalize(sub_embs, p=2, dim=-1)
    personas = personas.view(-1)
    user_ids = user_ids.view(-1)

    same_persona = personas[:, None] == personas[None, :]
    different_user = user_ids[:, None] != user_ids[None, :]
    not_same_session = ~torch.eye(B, dtype=torch.bool, device=sub_embs.device)
    pos_mask = same_persona & different_user & not_same_session
    valid = pos_mask.sum(dim=1) > 0
    if valid.sum() == 0:
        return None

    losses = []
    for m in range(M):
        anchor = z[:, m, :]
        for mp in range(M):
            if m == mp:
                continue
            other = z[:, mp, :]
            logits = anchor @ other.T / temperature
            log_denom = torch.logsumexp(logits, dim=1)
            pos_logits = logits.masked_fill(~pos_mask, -1e9)
            log_pos = torch.logsumexp(pos_logits, dim=1)
            losses.append(-(log_pos[valid] - log_denom[valid]).mean())
    if not losses:
        return None
    return torch.stack(losses).mean()


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------


def train_model(
    model: nn.Module,
    loader: DataLoader,
    name: str,
    device: torch.device,
    epochs: int,
    lr: float,
    mode: str = "ce",
    lambda_cl: float = 0.1,
    lambda_csc: float = 0.1,
    lambda_cspc: float = 0.05,
    temperature: float = 0.2,
    weight_decay: float = 0.0,
    grad_clip: Optional[float] = None,
) -> nn.Module:
    print(f"\n=== {name} ===")
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = tot_ce = tot_cl = tot_csc = tot_cspc = 0.0
        cnt = 0
        skipped = 0
        for batch in loader:
            if batch is None:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            cl = torch.tensor(0.0, device=device)
            csc = torch.tensor(0.0, device=device)
            cspc = torch.tensor(0.0, device=device)

            if mode == "cl4srec":
                logits, z1, z2 = model(batch, compute_contrastive=True)
                cl = info_nce_loss(z1, z2, temperature)
                loss_extra = lambda_cl * cl
            elif mode == "transformer":
                logits, z1, z2, masked_logits = model(batch, compute_contrastive=True)
                cl = info_nce_loss(z1, z2, temperature) + 0.2 * ce_loss(masked_logits, batch["target"])
                loss_extra = lambda_cl * cl
            elif mode in {"simple_fusion", "csc", "cspc", "persona_feature"}:
                logits, sub_embs = model(batch, return_sub_embs=True)
                loss_extra = torch.tensor(0.0, device=device)
                if mode == "csc":
                    csc = pairwise_csc_loss(sub_embs, temperature)
                    loss_extra = loss_extra + lambda_csc * csc
                elif mode == "cspc":
                    # CSPC extends CSC: keep same-session specialist alignment, add persona positives.
                    csc = pairwise_csc_loss(sub_embs, temperature)
                    raw_cspc = pairwise_cspc_loss(sub_embs, batch["persona"], batch["user_id"], temperature)
                    if raw_cspc is None:
                        skipped += 1
                        raw_cspc = torch.tensor(0.0, device=device)
                    cspc = raw_cspc
                    loss_extra = loss_extra + lambda_csc * csc + lambda_cspc * cspc
            else:
                logits = model(batch)[0]
                loss_extra = torch.tensor(0.0, device=device)

            ce = ce_loss(logits, batch["target"])
            loss = ce + loss_extra
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            tot_loss += loss.item()
            tot_ce += ce.item()
            tot_cl += cl.item() if torch.is_tensor(cl) else 0.0
            tot_csc += csc.item() if torch.is_tensor(csc) else 0.0
            tot_cspc += cspc.item() if torch.is_tensor(cspc) else 0.0
            cnt += 1
        if cnt:
            print(
                f"Ep{ep}: totalL={tot_loss/cnt:.3f} CE={tot_ce/cnt:.3f} "
                f"CL={tot_cl/cnt:.3f} CSC={tot_csc/cnt:.3f} CSPC={tot_cspc/cnt:.3f} "
                f"({cnt} batches, skipped_cspc={skipped})"
            )
        else:
            print(f"Ep{ep}: no usable batches")
    return model


def evaluate_model(
    model,
    cases: List[EvalCase],
    top_k_list: List[int],
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[int, List[int]]]:
    hits = Counter()
    ndcg = Counter()
    mrr = 0.0
    session_hits = {k: [] for k in top_k_list}

    if hasattr(model, "eval"):
        model.eval()

    with torch.no_grad():
        for case in cases:
            sc = model.score_dict(
                case.inp,
                case.candidates,
                device=device,
                persona=case.persona,
                user_id=case.user_idx,
            )
            rank = sorted(sc, key=sc.get, reverse=True)
            if case.target in rank:
                pos = rank.index(case.target)
                mrr += 1.0 / (pos + 1)
                for k in top_k_list:
                    hit = int(pos < k)
                    session_hits[k].append(hit)
                    if hit:
                        hits[k] += 1
                        ndcg[k] += 1.0 / math.log2(pos + 2)
            else:
                for k in top_k_list:
                    session_hits[k].append(0)

    n = len(cases)
    res = {"MRR": mrr / n if n else 0.0}
    for k in top_k_list:
        res[f"HR@{k}"] = hits[k] / n if n else 0.0
        res[f"NDCG@{k}"] = ndcg[k] / n if n else 0.0
    print(res)
    return res, session_hits


def paired_ttests(all_hits: Dict[str, Dict[int, List[int]]], top_k_list: List[int], alpha: float = 0.05) -> List[Dict]:
    print("\n" + "=" * 50)
    print("--- All-pairs significance tests on fixed candidate sets ---")
    print("=" * 50)
    rows = []
    for a_name, b_name in itertools.combinations(all_hits.keys(), 2):
        print(f"\n--- Paired T-test: {a_name} vs {b_name} ---")
        for k in top_k_list:
            a = np.asarray(all_hits[a_name][k], dtype=np.float64)
            b = np.asarray(all_hits[b_name][k], dtype=np.float64)
            if a.shape != b.shape or len(a) == 0:
                print(f"[HR@{k}] incompatible/empty arrays; skipped")
                continue
            if np.array_equal(a, b):
                print(f"[HR@{k}] identical; skipped")
                continue
            t, p = ttest_rel(a, b)
            mean_a, mean_b = float(a.mean()), float(b.mean())
            sig = bool(p < alpha)
            direction = f"{a_name} > {b_name}" if mean_a > mean_b else f"{b_name} > {a_name}"
            verdict = "✓ significant" if sig else "✗ not significant"
            print(f"[HR@{k}] t={t:+.3f} p={p:.4f} {verdict} ({direction})")
            rows.append(
                {
                    "model_a": a_name,
                    "model_b": b_name,
                    "metric": f"HR@{k}",
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "t": float(t),
                    "p": float(p),
                    "significant": sig,
                    "direction": direction,
                }
            )
    return rows


# -----------------------------------------------------------------------------
# Specialist helpers
# -----------------------------------------------------------------------------


def make_specialist_key(cat: str, loc: str) -> str:
    return f"{cat}__{loc}"


def specialist_segments(train_sessions: List[SessionSample]) -> Dict[str, List[SessionSample]]:
    seg = defaultdict(list)
    for s in train_sessions:
        seg[make_specialist_key(s.target_cat, s.target_loc)].append(s)
    return dict(seg)


def train_specialists(
    train_sessions: List[SessionSample],
    num_items: int,
    emb_dim: int,
    mask_token: int,
    max_len: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> Dict[str, STAMPRec]:
    print("\n" + "=" * 50)
    print("--- Pretraining category-locality specialists ---")
    print("=" * 50)
    experts = {}
    segs = specialist_segments(train_sessions)
    for key in sorted(segs.keys()):
        ss = segs[key]
        if len(ss) < batch_size:
            print(f"Skipping specialist {key}: only {len(ss)} sessions (< batch size)")
            continue
        print(f"Training specialist {key}: {len(ss)} target-segment sessions")
        ds = SessionDataset(ss, max_len=max_len, mask_token=mask_token, augment_views=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
        model = STAMPRec(num_items, emb_dim)
        model = train_model(model, dl, f"Specialist {key}", device, epochs, lr, mode="ce")
        experts[key] = model
    if not experts:
        raise RuntimeError("No specialists were trained. Check segments / batch size.")
    return experts


def build_meta_fusion_training_data(
    train_sessions: List[SessionSample],
    train_items: set,
    experts: Dict[str, STAMPRec],
    n_neg: int,
    max_cases: Optional[int],
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    X, y = [], []
    sessions = train_sessions.copy()
    rng.shuffle(sessions)
    if max_cases:
        sessions = sessions[:max_cases]
    train_items_list = sorted(train_items)
    for s in sessions:
        if len(s.seq) < 2:
            continue
        tgt, inp = s.seq[-1], s.seq[:-1]
        if tgt not in train_items:
            continue
        neg_pool = [x for x in train_items_list if x != tgt]
        if len(neg_pool) < n_neg:
            continue
        cands = rng.sample(neg_pool, n_neg) + [tgt]
        for c in cands:
            X.append([ex.score_dict(inp, [c], device).get(c, 0.0) for ex in experts.values()])
            y.append(1.0 if c == tgt else 0.0)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def train_meta_fusion(
    train_sessions: List[SessionSample],
    train_items: set,
    experts: Dict[str, STAMPRec],
    device: torch.device,
    batch_size: int,
    epochs: int,
    lr: float,
    seed: int,
    max_cases: Optional[int] = 20000,
) -> MetaFusionWrapper:
    print("\n=== Meta-Fusion training ===")
    X, y = build_meta_fusion_training_data(
        train_sessions=train_sessions,
        train_items=train_items,
        experts=experts,
        n_neg=19,
        max_cases=max_cases,
        seed=seed,
        device=device,
    )
    if len(X) == 0:
        raise RuntimeError("No meta-fusion training data generated.")
    fusion = FusionMLP(len(experts)).to(device)
    opt = optim.Adam(fusion.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    n_batches = math.ceil(len(X) / batch_size)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(X))
        epoch_loss = 0.0
        fusion.train()
        for start in range(0, len(X), batch_size):
            ids = idx[start : start + batch_size]
            xb = torch.tensor(X[ids], dtype=torch.float32, device=device)
            yb = torch.tensor(y[ids], dtype=torch.float32, device=device)
            opt.zero_grad()
            out = fusion(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        print(f"Fusion MLP Epoch {ep}, Loss: {epoch_loss / n_batches:.4f}")
    return MetaFusionWrapper(experts, fusion, device)


# -----------------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------------


def run_one_seed(args, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    seed_all(seed)
    device = get_device(args.device)
    print(f"Device = {device}; seed={seed}")

    if args.dataset == "synthetic":
        df = make_synthetic_df(
            n_users=args.n_synth_users,
            n_items=args.n_synth_items,
            n_sessions=args.n_synth_sessions,
            n_train_days=args.n_train_days,
            n_test_days=args.n_test_days,
            max_len=args.max_len,
            min_session_length=args.min_session_length,
            seed=seed,
        )
    else:
        df = load_csv_df(args.csv_path, top_categories=args.top_categories)

    df, item2idx, user2idx = basic_preprocess_ids(df, args.min_session_length)
    train_df, test_df = split_by_date(df, args.n_train_days, args.n_test_days)
    train_df, test_df, persona_meta = fit_train_only_personas(train_df, test_df, args.n_personas, seed)

    num_items = len(item2idx)
    mask_token = num_items + 1
    train_sessions = build_sessions_from_df(
        train_df,
        args.min_session_length,
        args.max_len,
        case_mode=args.train_case_mode,
        max_prefixes_per_session=args.max_train_prefixes_per_session,
        session_key=args.session_key,
    )
    test_sessions = build_sessions_from_df(
        test_df,
        args.min_session_length,
        args.max_len,
        case_mode=args.eval_case_mode,
        session_key=args.session_key,
    )
    train_items = set(train_df["aid"].astype(int).unique())

    print(
        f"Sessions/examples: train={len(train_sessions):,}, test={len(test_sessions):,}, "
        f"train_items={len(train_items):,}, train_case_mode={args.train_case_mode}, "
        f"eval_case_mode={args.eval_case_mode}, session_key={args.session_key}"
    )
    print_label_stats(train_sessions)

    eval_cases = build_eval_cases(
        test_df,
        train_items,
        args.n_negatives,
        args.max_len,
        seed + 999,
        eval_case_mode=args.eval_case_mode,
        max_eval_cases=args.max_eval_cases,
        session_key=args.session_key,
    )
    if len(eval_cases) == 0:
        raise RuntimeError("No evaluation cases were built. Check split or data.")

    # Datasets/loaders
    train_no_single_persona = filter_singleton_labels_sessions(train_sessions, "persona")
    ds_base = SessionDataset(train_sessions, args.max_len, mask_token, augment_views=False)
    dl_base = DataLoader(ds_base, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    ds_aug = SessionDataset(train_sessions, args.max_len, mask_token, augment_views=True)
    dl_aug = DataLoader(ds_aug, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    ds_persona = SessionDataset(train_no_single_persona, args.max_len, mask_token, augment_views=False)
    dl_persona = DataLoader(
        ds_persona,
        batch_sampler=GroupAwareSampler(
            ds_persona,
            label_key="persona",
            batch_size=args.batch_size,
            n_samples_per_group=args.n_samples_per_group,
            seed=seed,
        ),
        collate_fn=collate,
    )

    results = {}
    hits = {}
    models = {}

    # Baselines
    if not args.only_perspective:
        stamp = STAMPRec(num_items, args.emb_dim)
        stamp = train_model(stamp, dl_base, "STAMP", device, args.epochs, args.lr, mode="ce")
        results["STAMP"], hits["STAMP"] = evaluate_model(stamp, eval_cases, args.top_k_list, device)
        models["STAMP"] = stamp

        cl4 = STAMPCL4SRec(num_items, args.emb_dim, args.proj_dim)
        cl4 = train_model(
            cl4,
            dl_aug,
            "STAMP + CL4SRec",
            device,
            args.epochs,
            args.lr,
            mode="cl4srec",
            lambda_cl=args.lambda_cl,
            temperature=args.temperature,
        )
        results["STAMP + CL4SRec"], hits["STAMP + CL4SRec"] = evaluate_model(cl4, eval_cases, args.top_k_list, device)
        models["STAMP + CL4SRec"] = cl4

        if not args.skip_transformer:
            tr = TransformerMaskedCL(
                num_items=num_items,
                emb_dim=args.emb_dim,
                proj_dim=args.proj_dim,
                max_len=args.max_len,
                n_layers=args.transformer_layers,
                n_heads=args.transformer_heads,
                hidden_dim=args.hidden_dim,
                dropout=args.transformer_dropout,
                mask_token_id=mask_token,
            )
            tr = train_model(
                tr,
                dl_aug,
                "Transformer masked CL",
                device,
                args.epochs,
                args.lr,
                mode="transformer",
                lambda_cl=args.lambda_cl,
                temperature=args.temperature,
            )
            results["Transformer masked CL"], hits["Transformer masked CL"] = evaluate_model(tr, eval_cases, args.top_k_list, device)
            models["Transformer masked CL"] = tr

    # Specialists and fusion-family models
    experts = train_specialists(
        train_sessions,
        num_items=num_items,
        emb_dim=args.emb_dim,
        mask_token=mask_token,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.specialist_epochs,
        lr=args.lr,
        device=device,
        seed=seed,
    )
    specialist_keys = sorted(experts.keys())

    if not args.skip_ensemble:
        ens = EnsembleWrapper(experts, device)
        print("\n=== Ensemble ===")
        results["Ensemble"], hits["Ensemble"] = evaluate_model(ens, eval_cases, args.top_k_list, device)

    if not args.skip_meta:
        meta = train_meta_fusion(
            train_sessions,
            train_items,
            experts,
            device,
            batch_size=args.batch_size,
            epochs=args.fusion_epochs,
            lr=args.lr,
            seed=seed,
            max_cases=args.meta_max_cases,
        )
        print("\n=== Meta-Fusion ===")
        results["Meta-Fusion"], hits["Meta-Fusion"] = evaluate_model(meta, eval_cases, args.top_k_list, device)

    # Simple fusion ablation
    simple = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in simple.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    simple = train_model(simple, dl_base, "Simple Neural Fusion (ablation)", device, args.epochs, args.lr, mode="simple_fusion")
    results["Simple Neural Fusion (ablation)"], hits["Simple Neural Fusion (ablation)"] = evaluate_model(
        simple, eval_cases, args.top_k_list, device
    )

    # CSC exact ordered-pair loss
    csc_model = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in csc_model.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    csc_model = train_model(
        csc_model,
        dl_base,
        "CSC exact ordered-pair",
        device,
        args.epochs,
        args.lr,
        mode="csc",
        lambda_csc=args.lambda_csc,
        temperature=args.temperature,
    )
    results["CSC"], hits["CSC"] = evaluate_model(csc_model, eval_cases, args.top_k_list, device)

    # CSPC exact persona-positive loss. Use persona-balanced batches.
    cspc_model = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in cspc_model.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    cspc_model = train_model(
        cspc_model,
        dl_persona,
        "CSPC exact persona-positive",
        device,
        args.epochs,
        args.lr,
        mode="cspc",
        lambda_csc=args.lambda_csc,
        lambda_cspc=args.lambda_cspc,
        temperature=args.temperature,
    )
    results["CSPC"], hits["CSPC"] = evaluate_model(cspc_model, eval_cases, args.top_k_list, device)

    # Persona feature diagnostic: no contrastive loss.
    if not args.skip_persona_feature:
        n_personas_actual = int(max(train_df["persona"].max(), test_df["persona"].max()) + 1)
        pf = PersonaFeatureFusionModel(num_items, args.emb_dim, specialist_keys, n_personas_actual, pretrained=experts)
        pf = train_model(pf, dl_base, "Fusion + persona feature (diagnostic)", device, args.epochs, args.lr, mode="persona_feature")
        results["Fusion + persona feature (diagnostic)"], hits["Fusion + persona feature (diagnostic)"] = evaluate_model(
            pf, eval_cases, args.top_k_list, device
        )

    # Summary
    rows = []
    for name, res in results.items():
        row = {"Seed": seed, "Model": name}
        row.update({k: safe_float(v) for k, v in res.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    preferred_cols = ["Seed", "Model", "HR@10", "HR@20", "NDCG@10", "NDCG@20", "MRR", "HR@1", "HR@5", "HR@50"]
    cols = [c for c in preferred_cols if c in summary.columns] + [c for c in summary.columns if c not in preferred_cols]
    summary = summary[cols]
    print("\n" + "=" * 50)
    print("--- Summary results ---")
    print("=" * 50)
    print(summary.to_string(index=False))

    tests = pd.DataFrame(paired_ttests(hits, args.top_k_list))
    return summary, tests


def aggregate_and_save(all_summaries: List[pd.DataFrame], all_tests: List[pd.DataFrame], args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    summary = pd.concat(all_summaries, ignore_index=True)
    tests = pd.concat(all_tests, ignore_index=True) if all_tests else pd.DataFrame()

    raw_path = os.path.join(args.output_dir, f"{args.out_prefix}_raw_results.csv")
    summary.to_csv(raw_path, index=False)
    print(f"Saved raw results to {raw_path}")

    # Aggregate mean/std over seeds.
    metric_cols = [c for c in summary.columns if c not in {"Seed", "Model"}]
    agg = summary.groupby("Model")[metric_cols].agg(["mean", "std"]).reset_index()
    # Flatten columns.
    agg.columns = ["_".join([str(x) for x in col if x]) for col in agg.columns]
    agg_path = os.path.join(args.output_dir, f"{args.out_prefix}_mean_std_results.csv")
    agg.to_csv(agg_path, index=False)
    print(f"Saved mean/std results to {agg_path}")

    if not tests.empty:
        test_path = os.path.join(args.output_dir, f"{args.out_prefix}_paired_ttests.csv")
        tests.to_csv(test_path, index=False)
        print(f"Saved paired t-tests to {test_path}")

    config_path = os.path.join(args.output_dir, f"{args.out_prefix}_config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"Saved config to {config_path}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Corrected PerSpect exact CSC/CSPC experiment")

    # Dataset
    p.add_argument("--dataset", choices=["synthetic", "csv"], default="synthetic")
    p.add_argument("--csv-path", type=str, default="")
    p.add_argument("--top-categories", type=int, default=10)
    p.add_argument("--n-synth-users", type=int, default=10000)
    p.add_argument("--n-synth-items", type=int, default=10000)
    p.add_argument("--n-synth-sessions", type=int, default=500000)

    # Splits/session
    p.add_argument("--n-train-days", type=int, default=10)
    p.add_argument("--n-test-days", type=int, default=3)
    p.add_argument("--min-session-length", type=int, default=2)
    p.add_argument("--max-len", type=int, default=10)
    p.add_argument("--n-negatives", type=int, default=99)
    p.add_argument(
        "--train-case-mode",
        choices=["last", "prefix"],
        default="last",
        help="Training examples: last = one target per session/user-day; prefix = multiple prefix->next examples.",
    )
    p.add_argument(
        "--eval-case-mode",
        choices=["last", "prefix"],
        default="last",
        help="Evaluation cases: last = final target only; prefix = all valid prefix->next cases.",
    )
    p.add_argument(
        "--max-train-prefixes-per-session",
        type=int,
        default=0,
        help="Only used with --train-case-mode prefix. 0 = all prefixes; positive value = last N prefixes per session.",
    )
    p.add_argument(
        "--max-eval-cases",
        type=int,
        default=0,
        help="0 = use all valid eval cases. Positive value = randomly subsample eval cases.",
    )
    p.add_argument(
        "--session-key",
        choices=["auto", "user_day", "session_id"],
        default="auto",
        help="auto uses session_id if present, otherwise user_id+date.",
    )

    # Model/training
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--specialist-epochs", type=int, default=5)
    p.add_argument("--fusion-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--emb-dim", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--proj-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Transformer
    p.add_argument("--transformer-heads", type=int, default=2)
    p.add_argument("--transformer-layers", type=int, default=4)
    p.add_argument("--transformer-dropout", type=float, default=0.2)

    # Contrastive parameters: tune these.
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lambda-cl", type=float, default=0.1, help="Weight for STAMP+CL4SRec / Transformer contrastive loss")
    p.add_argument("--lambda-csc", type=float, default=0.1, help="Weight for exact CSC loss")
    p.add_argument("--lambda-cspc", type=float, default=0.05, help="Weight for CSPC persona-positive loss")
    p.add_argument("--n-personas", type=int, default=3)
    p.add_argument("--n-samples-per-group", type=int, default=4)
    p.add_argument("--freeze-specialists", action="store_true")

    # Optional skips for faster diagnostic runs.
    p.add_argument("--only-perspective", action="store_true", help="Skip STAMP/CL4SRec/Transformer baselines")
    p.add_argument("--skip-transformer", action="store_true")
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument("--skip-meta", action="store_true")
    p.add_argument("--skip-persona-feature", action="store_true")
    p.add_argument("--meta-max-cases", type=int, default=20000)

    # Outputs
    p.add_argument("--output-dir", type=str, default=".")
    p.add_argument("--out-prefix", type=str, default="perspect_exact")

    args = p.parse_args()
    args.top_k_list = [1, 5, 10, 20, 50]
    if args.dataset == "csv" and not args.csv_path:
        raise ValueError("--csv-path is required when --dataset csv")
    return args


def main():
    args = parse_args()
    t0 = time.time()
    all_summaries = []
    all_tests = []
    for seed in args.seeds:
        print("\n" + "#" * 80)
        print(f"Running seed {seed}")
        print("#" * 80)
        summary, tests = run_one_seed(args, seed)
        all_summaries.append(summary)
        all_tests.append(tests)
    aggregate_and_save(all_summaries, all_tests, args)
    print(f"Done in {(time.time() - t0) / 60:.2f} minutes.")


if __name__ == "__main__":
    main()
