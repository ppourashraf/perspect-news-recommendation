"""End-to-end runs of the commands and run scripts on tiny inputs.

These train real (very small) models. Skip them with `pytest -m "not slow"`.
"""

import json
import re
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd
import perspect_exact_csc_cspc as earlier_script
import pytest

from perspect import cli, diagnostics

pytestmark = pytest.mark.slow

ALL_MODELS = [
    "STAMP",
    "STAMP + CL4SRec",
    "Transformer masked CL",
    "Ensemble",
    "Meta-Fusion",
    "Simple Neural Fusion (ablation)",
    "CSC",
    "CSPC",
    "Fusion + persona feature (diagnostic)",
]
SPECIALIST_MODELS = ["Ensemble", "Simple Neural Fusion (ablation)", "CSC", "CSPC"]
CUTOFFS = [1, 5, 10, 20, 50]
METRICS = ["MRR"] + [f"{name}@{k}" for name in ("HR", "NDCG") for k in CUTOFFS]

# One epoch of everything: enough to exercise the code. Options given later on
# a command line replace earlier ones, so these can follow a run script's options.
ONE_EPOCH = ["--epochs", "1", "--specialist-epochs", "1", "--fusion-epochs", "1", "--device", "cpu"]
ONLY_SPECIALIST_MODELS = ["--only-perspective", "--skip-meta", "--skip-persona-feature"]
TINY_SYNTHETIC = [
    "--dataset", "synthetic",
    "--n-synth-users", "40",
    "--n-synth-items", "200",
    "--n-synth-sessions", "800",
    "--n-train-days", "5",
    "--n-test-days", "2",
]  # fmt: skip


def run_script_options(repo_root, name: str) -> list[str]:
    """The options that a script in scripts/ passes to its command."""
    text = (repo_root / "scripts" / name).read_text(encoding="utf-8")
    command = re.search(r"^(?:perspect-train|python \S+) \\\n(.*)", text, flags=re.M | re.S).group(1)
    return [word for word in shlex.split(command.replace("\\\n", " ")) if word != "$@"]


def run(main, args: list[str], monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", *args])
    main()


def check_results_table(results: pd.DataFrame) -> None:
    assert set(METRICS) <= set(results.columns)
    assert results[METRICS].notna().all().all()
    assert ((results[METRICS] >= 0) & (results[METRICS] <= 1)).all().all()
    hit_rates = results[[f"HR@{k}" for k in CUTOFFS]].to_numpy()
    assert (np.diff(hit_rates, axis=1) >= 0).all(), "HR@k must not decrease as k grows"
    # With a single relevant article, NDCG@1 is HR@1 and NDCG@k can never exceed HR@k.
    assert (results["NDCG@1"] == results["HR@1"]).all()
    for k in CUTOFFS:
        assert (results[f"NDCG@{k}"] <= results[f"HR@{k}"] + 1e-12).all()


def test_quick_start_script_trains_and_evaluates_every_model(repo_root, tmp_path, monkeypatch):
    # The options of scripts/run_sample.sh, cut down to one epoch and 40 evaluation cases.
    monkeypatch.chdir(repo_root)
    options = run_script_options(repo_root, "run_sample.sh")
    shorter = [*ONE_EPOCH, "--meta-max-cases", "20", "--max-eval-cases", "40"]
    run(cli.main, [*options, *shorter, "--output-dir", str(tmp_path), "--out-prefix", "run"], monkeypatch)

    results = pd.read_csv(tmp_path / "run_raw_results.csv")
    assert results["Model"].tolist() == ALL_MODELS
    assert results["Seed"].unique().tolist() == [42]
    check_results_table(results)

    averaged = pd.read_csv(tmp_path / "run_mean_std_results.csv")
    assert sorted(averaged["Model"]) == sorted(ALL_MODELS)
    assert {"HR@10_mean", "HR@10_std", "MRR_mean", "MRR_std"} <= set(averaged.columns)

    tests = pd.read_csv(tmp_path / "run_paired_ttests.csv")
    assert {"model_a", "model_b", "metric", "t", "p", "significant", "direction"} <= set(tests.columns)
    assert set(tests["model_a"]) | set(tests["model_b"]) <= set(ALL_MODELS)

    config = json.loads((tmp_path / "run_config.json").read_text())
    assert config["train_case_mode"] == config["eval_case_mode"] == "prefix"
    assert config["target_mode"] == "last-item"  # what the quick start uses
    assert (config["seeds"], config["batch_size"], config["max_eval_cases"]) == ([42], 32, 40)


def test_a_seed_gives_the_same_numbers_every_time_and_target_mode_changes_them(sample_csv, tmp_path, monkeypatch):
    options = [
        "--dataset", "csv", "--csv-path", str(sample_csv),
        "--n-train-days", "10", "--n-test-days", "3",
        "--train-case-mode", "prefix", "--eval-case-mode", "prefix",
        "--batch-size", "32", "--max-eval-cases", "60",
        *ONE_EPOCH, *ONLY_SPECIALIST_MODELS,
        "--output-dir", str(tmp_path),
    ]  # fmt: skip

    # Seed 5 is run twice with seed 6 in between. Both seed-5 runs must agree to
    # the last digit: nothing may carry over from one seed to the next.
    seeds = ["--seeds", "5", "6", "5"]
    run(cli.main, [*options, *seeds, "--target-mode", "last-item", "--out-prefix", "last_item"], monkeypatch)
    results = pd.read_csv(tmp_path / "last_item_raw_results.csv")
    assert results["Seed"].tolist() == [5] * 4 + [6] * 4 + [5] * 4
    assert results["Model"].tolist() == SPECIALIST_MODELS * 3
    check_results_table(results)

    first, other_seed, repeat = (results.iloc[i : i + 4].reset_index(drop=True) for i in (0, 4, 8))
    pd.testing.assert_frame_equal(first, repeat, check_exact=True)
    assert not first[METRICS].equals(other_seed[METRICS])

    averaged = pd.read_csv(tmp_path / "last_item_mean_std_results.csv")
    assert averaged["HR@10_std"].notna().all()  # a spread exists once there are several runs

    # The same seed with the other target mode trains different models. That has
    # to hold for the specialists too: the Ensemble row is nothing but their
    # averaged scores, so it only changes if --target-mode reached their training.
    run(
        cli.main, [*options, "--seeds", "5", "--target-mode", "last-column", "--out-prefix", "last_column"], monkeypatch
    )
    other = pd.read_csv(tmp_path / "last_column_raw_results.csv")
    check_results_table(other)
    assert other["Model"].tolist() == SPECIALIST_MODELS
    for row in range(len(SPECIALIST_MODELS)):
        assert not other.loc[row, METRICS].equals(first.loc[row, METRICS]), f"{SPECIALIST_MODELS[row]} did not change"


def test_ebnerd_script_passes_the_papers_settings(repo_root, sample_csv, monkeypatch):
    options = [str(sample_csv) if word == "$csv" else word for word in run_script_options(repo_root, "run_ebnerd.sh")]
    monkeypatch.setattr(sys, "argv", ["perspect-train", *options])
    args = cli.parse_args()
    assert (args.n_train_days, args.n_test_days, args.top_categories) == (21, 15, 10)
    assert (args.train_case_mode, args.eval_case_mode) == ("prefix", "prefix")
    assert (args.epochs, args.specialist_epochs, args.batch_size, args.seeds) == (5, 5, 128, [42])
    assert (args.temperature, args.lambda_cl, args.lambda_csc, args.lambda_cspc) == (0.2, 0.1, 0.1, 0.05)
    assert args.target_mode == "last-column"  # the default, as in the original scripts


def test_synthetic_script_calls_the_earlier_script_with_options_it_accepts(repo_root, tmp_path, monkeypatch):
    text = (repo_root / "scripts" / "run_synthetic.sh").read_text(encoding="utf-8")
    assert "python paper_scripts/perspect_exact_csc_cspc.py" in text

    options = run_script_options(repo_root, "run_synthetic.sh")
    monkeypatch.setattr(sys, "argv", ["perspect_exact_csc_cspc.py", *options])
    args = earlier_script.parse_args()
    assert (args.dataset, args.n_train_days, args.n_test_days) == ("synthetic", 10, 3)

    # The same script on a small log, one epoch.
    smaller = [*TINY_SYNTHETIC, *ONE_EPOCH, "--batch-size", "16", "--n-negatives", "20", "--meta-max-cases", "20"]
    run(earlier_script.main, [*options, *smaller, "--output-dir", str(tmp_path), "--out-prefix", "run"], monkeypatch)
    results = pd.read_csv(tmp_path / "run_raw_results.csv")
    assert results["Model"].tolist() == ALL_MODELS
    check_results_table(results)


def test_diagnostics_command_writes_its_tables_and_report(sample_csv, tmp_path, monkeypatch):
    options = ["--dataset", "csv", "--csv-path", str(sample_csv), "--n-train-days", "10", "--n-test-days", "3"]
    run(diagnostics.main, [*options, "--out-dir", str(tmp_path)], monkeypatch)

    expected_files = {
        "jsd_global_context.csv",
        "jsd_user_train.csv",
        "jsd_user_test.csv",
        "jsd_persona_train.csv",
        "jsd_persona_test.csv",
        "jsd_train_eval_shift.csv",
        "specialist_support_train_targets.csv",
        "eval_cases_by_user_jsd_bucket.csv",
        "train_target_cases_sample_or_full.csv",
        "eval_target_cases_sample_or_full.csv",
        "jsd_summary.json",
        "jsd_report.md",
    }
    assert {path.name for path in tmp_path.iterdir()} == expected_files

    summary = json.loads((tmp_path / "jsd_summary.json").read_text())
    assert summary["dataset"]["rows_train"] + summary["dataset"]["rows_test"] == 5360
    assert summary["dataset"]["eval_target_cases_valid"] == 952  # the cases perspect-train evaluates
    assert summary["specialist_support_summary"]["n_specialists"] == 6
    assert [row["split"] for row in summary["global_context_jsd"]] == ["train", "test", "full"]
    for row in summary["global_context_jsd"]:
        assert 0 <= row["jsd_local_vs_nonlocal"] <= 1

    assert (tmp_path / "jsd_report.md").read_text().startswith("# PerSpect JSD diagnostics report")


def test_diagnostics_command_runs_on_a_small_synthetic_log(tmp_path, monkeypatch):
    options = [*TINY_SYNTHETIC, "--min-user-local", "1", "--min-user-nonlocal", "1"]
    run(diagnostics.main, [*options, "--out-dir", str(tmp_path)], monkeypatch)
    summary = json.loads((tmp_path / "jsd_summary.json").read_text())
    assert (summary["dataset"]["dates_train"], summary["dataset"]["dates_test"]) == (5, 2)


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "perspect"],
        ["-m", "perspect.diagnostics"],
        ["scripts/make_sample_data.py"],
        ["paper_scripts/perspect_exact_case_modes.py"],
        ["paper_scripts/perspect_exact_csc_cspc.py"],
        ["paper_scripts/perspect_jsd_diagnostics.py"],
    ],
    ids=lambda command: command[-1],
)
def test_every_command_starts_from_any_working_directory(command, repo_root, tmp_path):
    # paper_scripts/perspect_jsd_diagnostics.py imports its sibling script, so
    # this also checks that it finds it when run from somewhere else.
    if command[0] != "-m":
        command = [str(repo_root / command[0])]
    completed = subprocess.run(
        [sys.executable, *command, "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("usage:")
