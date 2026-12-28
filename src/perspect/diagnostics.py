"""
PerSpect JSD diagnostics for click data.

This is CPU-only and stats-only. It measures whether local and non-local
category distributions are meaningfully different at global, user, and persona
levels, and whether train/eval target distributions shift under last/prefix
case construction.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from perspect.data import basic_preprocess_ids, load_csv_df, make_synthetic_df, split_by_date
from perspect.personas import fit_train_only_personas
from perspect.sessions import get_session_group_cols

EPS = 1e-12
DEFAULT_SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_json(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return safe_json(obj.tolist())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def save_json(obj: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(safe_json(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def jsd_from_arrays(p: np.ndarray, q: np.ndarray, eps: float = EPS) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        return np.nan
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    m = 0.5 * (p + q)
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    m_safe = np.clip(m, eps, 1.0)
    return float(0.5 * (np.sum(p_safe * np.log2(p_safe / m_safe)) + np.sum(q_safe * np.log2(q_safe / m_safe))))


def align_series(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    idx = sorted(set(a.index.astype(str)) | set(b.index.astype(str)))
    av = np.array([float(a.get(i, 0.0)) for i in idx], dtype=np.float64)
    bv = np.array([float(b.get(i, 0.0)) for i in idx], dtype=np.float64)
    return av, bv


def jsd_from_series(a: pd.Series, b: pd.Series) -> float:
    av, bv = align_series(a, b)
    return jsd_from_arrays(av, bv)


def total_variation_from_series(a: pd.Series, b: pd.Series) -> float:
    av, bv = align_series(a, b)
    if av.sum() <= 0 or bv.sum() <= 0:
        return np.nan
    av = av / av.sum()
    bv = bv / bv.sum()
    return float(0.5 * np.abs(av - bv).sum())


def entropy_from_series(a: pd.Series, eps: float = EPS) -> float:
    v = a.astype(float).values
    if v.sum() <= 0:
        return np.nan
    p = np.clip(v / (v.sum() + eps), eps, 1.0)
    return float(-np.sum(p * np.log2(p)))


def topk_overlap(a: pd.Series, b: pd.Series, k: int = 5) -> float:
    aa = set(a.sort_values(ascending=False).head(k).index.astype(str).tolist())
    bb = set(b.sort_values(ascending=False).head(k).index.astype(str).tolist())
    if not aa and not bb:
        return np.nan
    return float(len(aa & bb) / max(1, len(aa | bb)))


def summarize_numeric(values: Iterable[float]) -> dict[str, Any]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def global_context_jsd(df: pd.DataFrame, split_name: str, topic_col: str) -> dict[str, Any]:
    local = df[df["local_global"] == "local"][topic_col].value_counts()
    non = df[df["local_global"] == "non-local"][topic_col].value_counts()
    return {
        "split": split_name,
        "topic_col": topic_col,
        "n_rows": int(len(df)),
        "n_local": int((df["local_global"] == "local").sum()),
        "n_nonlocal": int((df["local_global"] == "non-local").sum()),
        "local_share": float((df["local_global"] == "local").mean()) if len(df) else np.nan,
        "jsd_local_vs_nonlocal": jsd_from_series(local, non),
        "tvd_local_vs_nonlocal": total_variation_from_series(local, non),
        "entropy_local": entropy_from_series(local),
        "entropy_nonlocal": entropy_from_series(non),
        "top5_overlap": topk_overlap(local, non, k=5),
    }


def user_jsd_table(
    df: pd.DataFrame, split_name: str, topic_col: str, min_local: int, min_nonlocal: int
) -> pd.DataFrame:
    rows = []
    for uid, g in df.groupby("user_id", sort=False):
        local = g[g["local_global"] == "local"][topic_col].value_counts()
        non = g[g["local_global"] == "non-local"][topic_col].value_counts()
        n_local = int(local.sum())
        n_non = int(non.sum())
        if n_local < min_local or n_non < min_nonlocal:
            continue
        entropy_local = entropy_from_series(local)
        entropy_nonlocal = entropy_from_series(non)
        rows.append(
            {
                "split": split_name,
                "user_id": uid,
                "n_local": n_local,
                "n_nonlocal": n_non,
                "local_share": n_local / max(1, n_local + n_non),
                "jsd": jsd_from_series(local, non),
                "tvd": total_variation_from_series(local, non),
                "entropy_local": entropy_local,
                "entropy_nonlocal": entropy_nonlocal,
                "abs_entropy_diff": abs(entropy_local - entropy_nonlocal),
                "top5_overlap": topk_overlap(local, non, k=5),
                "n_topics_local": int(local.shape[0]),
                "n_topics_nonlocal": int(non.shape[0]),
                "n_topics_union": int(len(set(local.index.astype(str)) | set(non.index.astype(str)))),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["jsd_bucket"] = pd.cut(
            out["jsd"],
            bins=[-0.001, 0.05, 0.15, 0.30, 1.001],
            labels=["very_low_<=0.05", "low_0.05_0.15", "medium_0.15_0.30", "high_>0.30"],
        )
    return out


def persona_jsd_table(df: pd.DataFrame, split_name: str, topic_col: str) -> pd.DataFrame:
    rows = []
    for persona, g in df.groupby("persona", sort=True):
        local = g[g["local_global"] == "local"][topic_col].value_counts()
        non = g[g["local_global"] == "non-local"][topic_col].value_counts()
        rows.append(
            {
                "split": split_name,
                "persona": int(persona),
                "n_rows": int(len(g)),
                "n_users": int(g["user_id"].nunique()),
                "n_local": int(local.sum()),
                "n_nonlocal": int(non.sum()),
                "local_share": float((g["local_global"] == "local").mean()) if len(g) else np.nan,
                "jsd": jsd_from_series(local, non),
                "tvd": total_variation_from_series(local, non),
                "entropy_local": entropy_from_series(local),
                "entropy_nonlocal": entropy_from_series(non),
                "top5_overlap": topk_overlap(local, non, k=5),
            }
        )
    return pd.DataFrame(rows)


def build_target_cases(
    df: pd.DataFrame, session_cols: list[str], case_mode: str, train_items: set[int] | None = None
) -> pd.DataFrame:
    rows = []
    df_sorted = df.sort_values(session_cols + ["timestamp"])
    for _, g in df_sorted.groupby(session_cols, sort=False):
        if len(g) < 2:
            continue
        aids = g["aid"].astype(int).tolist()
        cats = g["category"].astype(str).tolist()
        locs = g["local_global"].astype(str).tolist()
        users = g["user_id"].astype(str).tolist()
        dates = g["date"].tolist()
        positions = [len(aids) - 1] if case_mode == "last" else list(range(1, len(aids)))
        for pos in positions:
            target = int(aids[pos])
            prefix = aids[:pos]
            if train_items is None:
                target_in_train = True
                context_has_train_item = True
            else:
                target_in_train = target in train_items
                context_has_train_item = any(int(x) in train_items for x in prefix)
            rows.append(
                {
                    "user_id": users[pos],
                    "date": str(dates[pos]),
                    "target_aid": target,
                    "target_category": cats[pos],
                    "target_local_global": locs[pos],
                    "target_segment": f"{cats[pos]}__{locs[pos]}",
                    "prefix_len": int(pos),
                    "target_in_train": bool(target_in_train),
                    "context_has_train_item": bool(context_has_train_item),
                    "valid_eval": bool(target_in_train and context_has_train_item),
                }
            )
    return pd.DataFrame(rows)


def train_eval_shift_table(
    train_cases: pd.DataFrame, eval_cases: pd.DataFrame, valid_only: bool = True
) -> pd.DataFrame:
    eval_use = eval_cases[eval_cases["valid_eval"]].copy() if valid_only else eval_cases.copy()
    eval_label = "eval_valid" if valid_only else "eval_all"
    rows = []
    for col in ["target_category", "target_local_global", "target_segment"]:
        train_counts = train_cases[col].value_counts()
        eval_counts = eval_use[col].value_counts()
        rows.append(
            {
                "comparison": f"train_targets_vs_{eval_label}",
                "dimension": col,
                "train_n": int(len(train_cases)),
                "eval_n": int(len(eval_use)),
                "jsd": jsd_from_series(train_counts, eval_counts),
                "tvd": total_variation_from_series(train_counts, eval_counts),
                "top5_overlap": topk_overlap(train_counts, eval_counts, k=5),
            }
        )
    return pd.DataFrame(rows)


def specialist_support_table(train_cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg, g in train_cases.groupby("target_segment", sort=False):
        rows.append(
            {
                "target_segment": seg,
                "target_category": g["target_category"].iloc[0],
                "target_local_global": g["target_local_global"].iloc[0],
                "train_target_cases": int(len(g)),
                "unique_target_items": int(g["target_aid"].nunique()),
                "median_prefix_len": float(g["prefix_len"].median()),
                "mean_prefix_len": float(g["prefix_len"].mean()),
            }
        )
    out = pd.DataFrame(rows).sort_values("train_target_cases", ascending=False)
    if not out.empty:
        out["support_bucket"] = pd.cut(
            out["train_target_cases"],
            bins=[-1, 127, 499, 999, 4999, 10**12],
            labels=["<batch_128", "128_499", "500_999", "1000_4999", ">=5000"],
        )
    return out


def eval_cases_by_user_jsd(eval_cases: pd.DataFrame, user_train_jsd: pd.DataFrame) -> pd.DataFrame:
    if eval_cases.empty or user_train_jsd.empty:
        return pd.DataFrame()
    valid = eval_cases[eval_cases["valid_eval"]].copy()
    merged = valid.merge(
        user_train_jsd[["user_id", "jsd", "jsd_bucket", "n_local", "n_nonlocal"]], on="user_id", how="left"
    )
    rows = []
    for bucket, g in merged.groupby("jsd_bucket", dropna=False):
        rows.append(
            {
                "jsd_bucket": str(bucket),
                "valid_eval_cases": int(len(g)),
                "unique_users": int(g["user_id"].nunique()),
                "median_user_jsd": float(g["jsd"].median()) if g["jsd"].notna().any() else np.nan,
                "target_local_share": float((g["target_local_global"] == "local").mean()) if len(g) else np.nan,
                "top_target_segments": "; ".join(g["target_segment"].value_counts().head(5).index.astype(str).tolist()),
            }
        )
    return pd.DataFrame(rows).sort_values("valid_eval_cases", ascending=False)


def make_markdown_report(args: argparse.Namespace, summary: dict[str, Any], out_dir: Path) -> None:
    lines = [
        "# PerSpect JSD diagnostics report",
        "",
        "## Why this matters",
        "",
        "This diagnostic measures how different local and non-local topical distributions are. If user-level or global JSD is low, category-locality specialists may be less semantically distinct, which can explain smaller CSC/CSPC gains.",
        "",
        "## Run configuration",
    ]
    for k, v in vars(args).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Dataset summary"])
    for k, v in summary["dataset"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Global local-vs-nonlocal JSD"])
    for row in summary["global_context_jsd"]:
        lines.append(
            f"- {row['split']}: JSD={row['jsd_local_vs_nonlocal']:.4f}, "
            f"TVD={row['tvd_local_vs_nonlocal']:.4f}, local_share={row['local_share']:.4f}, "
            f"top5_overlap={row['top5_overlap']:.4f}"
        )
    uj = summary["user_train_jsd_summary"]
    lines.extend(
        [
            "",
            "## User-level train JSD summary",
            "",
            f"- Qualified users: {uj['n']}",
            f"- Median JSD: {uj['median']}",
            f"- Mean JSD: {uj['mean']}",
            f"- P10/P25/P75/P90: {uj['p10']} / {uj['p25']} / {uj['p75']} / {uj['p90']}",
            "",
            "## Train/eval target-shift JSD",
        ]
    )
    for row in summary["train_eval_shift"]:
        lines.append(f"- {row['dimension']}: JSD={row['jsd']:.4f}, TVD={row['tvd']:.4f}, eval_n={row['eval_n']}")
    sp = summary["specialist_support_summary"]
    lines.extend(
        [
            "",
            "## Specialist support",
            "",
            f"- Number of specialists: {sp['n_specialists']}",
            f"- Specialists with <128 target cases: {sp['n_lt_128']}",
            f"- Specialists with <500 target cases: {sp['n_lt_500']}",
            f"- Specialists with <1000 target cases: {sp['n_lt_1000']}",
            "",
            "## Output files",
        ]
    )
    for name in [
        "jsd_global_context.csv",
        "jsd_user_train.csv",
        "jsd_user_test.csv",
        "jsd_persona_train.csv",
        "jsd_persona_test.csv",
        "jsd_train_eval_shift.csv",
        "specialist_support_train_targets.csv",
        "eval_cases_by_user_jsd_bucket.csv",
        "jsd_summary.json",
    ]:
        lines.append(f"- `{name}`")
    (out_dir / "jsd_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["csv", "synthetic"], required=True)
    p.add_argument("--csv-path", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-train-days", type=int, default=21)
    p.add_argument("--n-test-days", type=int, default=7)
    p.add_argument("--top-categories", type=int, default=10)
    p.add_argument("--session-key", choices=["auto", "user_day", "session_id"], default="auto")
    p.add_argument("--min-session-length", type=int, default=2)
    p.add_argument("--max-len", type=int, default=10)
    p.add_argument("--train-case-mode", choices=["last", "prefix"], default="prefix")
    p.add_argument("--eval-case-mode", choices=["last", "prefix"], default="prefix")
    p.add_argument("--n-personas", type=int, default=3)
    p.add_argument("--min-user-local", type=int, default=10)
    p.add_argument("--min-user-nonlocal", type=int, default=10)
    p.add_argument("--n-synth-users", type=int, default=10000)
    p.add_argument("--n-synth-items", type=int, default=10000)
    p.add_argument("--n-synth-sessions", type=int, default=500000)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir).expanduser().resolve()
    ensure_dir(out_dir)

    if args.dataset == "csv":
        df = load_csv_df(args.csv_path, top_categories=args.top_categories)
    else:
        df = make_synthetic_df(
            n_users=args.n_synth_users,
            n_items=args.n_synth_items,
            n_sessions=args.n_synth_sessions,
            n_train_days=args.n_train_days,
            n_test_days=args.n_test_days,
            max_len=args.max_len,
            min_session_length=args.min_session_length,
            seed=args.seed,
        )

    df, _, _ = basic_preprocess_ids(df, args.min_session_length)
    train, test = split_by_date(df, args.n_train_days, args.n_test_days)
    train, test, persona_info = fit_train_only_personas(train, test, args.n_personas, args.seed)
    full = pd.concat([train, test], ignore_index=True)
    session_cols = get_session_group_cols(full, args.session_key)
    train_items = set(train["aid"].astype(int).unique())

    global_df = pd.DataFrame(
        [
            global_context_jsd(train, "train", "category"),
            global_context_jsd(test, "test", "category"),
            global_context_jsd(full, "full", "category"),
        ]
    )
    global_df.to_csv(out_dir / "jsd_global_context.csv", index=False)

    user_train = user_jsd_table(train, "train", "category", args.min_user_local, args.min_user_nonlocal)
    user_test = user_jsd_table(test, "test", "category", args.min_user_local, args.min_user_nonlocal)
    user_train.to_csv(out_dir / "jsd_user_train.csv", index=False)
    user_test.to_csv(out_dir / "jsd_user_test.csv", index=False)

    persona_train = persona_jsd_table(train, "train", "category")
    persona_test = persona_jsd_table(test, "test", "category")
    persona_train.to_csv(out_dir / "jsd_persona_train.csv", index=False)
    persona_test.to_csv(out_dir / "jsd_persona_test.csv", index=False)

    print("Building train target cases...")
    train_cases = build_target_cases(train, session_cols, args.train_case_mode, train_items=None)
    print("Building eval target cases...")
    eval_cases = build_target_cases(test, session_cols, args.eval_case_mode, train_items=train_items)
    train_cases.to_csv(out_dir / "train_target_cases_sample_or_full.csv", index=False)
    eval_cases.to_csv(out_dir / "eval_target_cases_sample_or_full.csv", index=False)

    shift = pd.concat(
        [
            train_eval_shift_table(train_cases, eval_cases, valid_only=True),
            train_eval_shift_table(train_cases, eval_cases, valid_only=False),
        ],
        ignore_index=True,
    )
    shift.to_csv(out_dir / "jsd_train_eval_shift.csv", index=False)

    support = specialist_support_table(train_cases)
    support.to_csv(out_dir / "specialist_support_train_targets.csv", index=False)

    eval_by_bucket = eval_cases_by_user_jsd(eval_cases, user_train)
    eval_by_bucket.to_csv(out_dir / "eval_cases_by_user_jsd_bucket.csv", index=False)

    valid_eval_count = int(eval_cases["valid_eval"].sum()) if not eval_cases.empty else 0
    support_summary = {
        "n_specialists": int(len(support)),
        "n_lt_128": int((support["train_target_cases"] < 128).sum()) if not support.empty else 0,
        "n_lt_500": int((support["train_target_cases"] < 500).sum()) if not support.empty else 0,
        "n_lt_1000": int((support["train_target_cases"] < 1000).sum()) if not support.empty else 0,
        "min_cases": int(support["train_target_cases"].min()) if not support.empty else None,
        "median_cases": float(support["train_target_cases"].median()) if not support.empty else None,
        "max_cases": int(support["train_target_cases"].max()) if not support.empty else None,
    }
    summary = {
        "config": vars(args),
        "persona_info": persona_info,
        "dataset": {
            "rows_full": int(len(full)),
            "rows_train": int(len(train)),
            "rows_test": int(len(test)),
            "users_full": int(full["user_id"].nunique()),
            "users_train": int(train["user_id"].nunique()),
            "users_test": int(test["user_id"].nunique()),
            "items_full": int(full["aid"].nunique()),
            "items_train": int(train["aid"].nunique()),
            "items_test": int(test["aid"].nunique()),
            "item_overlap_train_test": int(len(set(train["aid"]) & set(test["aid"]))),
            "dates_full": int(full["date"].nunique()),
            "dates_train": int(train["date"].nunique()),
            "dates_test": int(test["date"].nunique()),
            "session_cols": session_cols,
            "train_case_mode": args.train_case_mode,
            "eval_case_mode": args.eval_case_mode,
            "train_target_cases": int(len(train_cases)),
            "eval_target_cases_all": int(len(eval_cases)),
            "eval_target_cases_valid": valid_eval_count,
            "eval_invalid_target_not_train": int((~eval_cases["target_in_train"]).sum()) if not eval_cases.empty else 0,
            "eval_invalid_no_train_context": int(
                (eval_cases["target_in_train"] & ~eval_cases["context_has_train_item"]).sum()
            )
            if not eval_cases.empty
            else 0,
        },
        "global_context_jsd": global_df.to_dict(orient="records"),
        "user_train_jsd_summary": summarize_numeric(user_train["jsd"].values if not user_train.empty else []),
        "user_test_jsd_summary": summarize_numeric(user_test["jsd"].values if not user_test.empty else []),
        "persona_train": persona_train.to_dict(orient="records"),
        "persona_test": persona_test.to_dict(orient="records"),
        "train_eval_shift": shift[shift["comparison"] == "train_targets_vs_eval_valid"].to_dict(orient="records"),
        "specialist_support_summary": support_summary,
        "eval_cases_by_user_jsd_bucket": eval_by_bucket.to_dict(orient="records"),
    }
    save_json(summary, out_dir / "jsd_summary.json")
    make_markdown_report(args, summary, out_dir)

    print("\nDone.")
    print(f"Output directory: {out_dir}")
    print("Key numbers:")
    print(
        "Global train JSD local-vs-nonlocal:",
        global_df.loc[global_df["split"] == "train", "jsd_local_vs_nonlocal"].iloc[0],
    )
    print("User train median JSD:", summary["user_train_jsd_summary"]["median"])
    print("Valid eval cases:", valid_eval_count)
    print("Specialists <1000 cases:", support_summary["n_lt_1000"])
    print(f"Read report: {out_dir / 'jsd_report.md'}")


if __name__ == "__main__":
    main()
