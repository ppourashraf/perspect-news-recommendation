"""Command line for the main experiment."""

from __future__ import annotations

import argparse
import time

from perspect.experiment import aggregate_and_save, run_one_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train and compare PerSpect (CSC, CSPC) and its baselines")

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
    p.add_argument(
        "--target-mode",
        choices=["last-column", "last-item"],
        default="last-column",
        help="Where the training target is read from in a padded batch: last-column reads the last column, "
        "as the original scripts do; last-item reads each session's own last article.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Transformer
    p.add_argument("--transformer-heads", type=int, default=2)
    p.add_argument("--transformer-layers", type=int, default=4)
    p.add_argument("--transformer-dropout", type=float, default=0.2)

    # Contrastive parameters: tune these.
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument(
        "--lambda-cl", type=float, default=0.1, help="Weight for STAMP+CL4SRec / Transformer contrastive loss"
    )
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
    p.add_argument("--out-prefix", type=str, default="perspect")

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
