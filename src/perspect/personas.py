"""Reader personas, fitted with k-means on training behavior only."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import pandas as pd
from sklearn.cluster import KMeans

from perspect.sessions import SessionSample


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
