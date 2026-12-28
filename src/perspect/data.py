"""Loading, generating, cleaning and splitting click data."""

from __future__ import annotations

import random
from datetime import timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd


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
    users = [f"U{u + 1}" for u in range(n_users)]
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
