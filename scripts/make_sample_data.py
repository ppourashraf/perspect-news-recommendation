#!/usr/bin/env python3
"""Generate the small, made-up click log in sample_data/sample_clicks.csv.

Every user, article and click is invented by a random number generator. Nothing
here comes from a newsroom, from EB-NeRD, or from any real reader. The file only
shows the expected input format and lets you run the code end to end. Results on
it say nothing about how well the models work on real news data.

    python scripts/make_sample_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["Community", "Sports", "Arts"]
LOCALITIES = ["local", "non-local"]


def make_sample(n_users: int, n_articles: int, n_days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    articles = pd.DataFrame(
        {
            "article_id": np.arange(1, n_articles + 1),
            "category": rng.choice(CATEGORIES, size=n_articles),
            "local_global": rng.choice(LOCALITIES, size=n_articles),
            "popularity": rng.pareto(1.5, size=n_articles) + 0.1,
        }
    )
    pools = {}
    for key, group in articles.groupby(["category", "local_global"]):
        weights = group["popularity"].to_numpy()
        pools[key] = (group["article_id"].to_numpy(), weights / weights.sum())
    info = articles.set_index("article_id")

    rows = []
    for user in range(1, n_users + 1):
        # Each invented reader has one favorite topic for local news and another
        # for non-local news, plus an overall leaning toward local stories.
        favorite = {loc: rng.choice(CATEGORIES) for loc in LOCALITIES}
        local_share = rng.choice([0.2, 0.5, 0.8])
        for day in range(n_days):
            if rng.random() > 0.6:
                continue
            start = pd.Timestamp("2025-01-01") + pd.Timedelta(days=day, hours=int(rng.integers(6, 21)))
            for click in range(int(rng.integers(2, 8))):
                loc = "local" if rng.random() < local_share else "non-local"
                cat = favorite[loc] if rng.random() < 0.8 else rng.choice(CATEGORIES)
                ids, weights = pools[(cat, loc)]
                article = int(rng.choice(ids, p=weights))
                rows.append(
                    {
                        "user_id": f"sample_user_{user:03d}",
                        "article_id": article,
                        "timestamp": start + pd.Timedelta(minutes=3 * click),
                        "category": info.at[article, "category"],
                        "local_global": info.at[article, "local_global"],
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-users", type=int, default=150)
    p.add_argument("--n-articles", type=int, default=300)
    p.add_argument("--n-days", type=int, default=13)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "sample_data" / "sample_clicks.csv"
    )
    args = p.parse_args()

    df = make_sample(args.n_users, args.n_articles, args.n_days, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} made-up clicks from {df['user_id'].nunique()} made-up users to {args.out}")


if __name__ == "__main__":
    main()
