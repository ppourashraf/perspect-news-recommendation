"""With its default settings, the package must give the same results as the original main script."""

import sys

import pandas as pd
import perspect_exact_case_modes as original
import pytest

from perspect import cli

# Each test trains every model, once or twice. Skip them with `pytest -m "not slow"`.
pytestmark = pytest.mark.slow

OPTIONS = """--dataset synthetic --n-synth-users 60 --n-synth-items 200 --n-synth-sessions 400
--epochs 1 --specialist-epochs 1 --fusion-epochs 1 --batch-size 16 --emb-dim 16 --hidden-dim 16 --proj-dim 16
--transformer-layers 1 --meta-max-cases 10 --max-eval-cases 60 --device cpu --out-prefix run""".split()


def run(main, out_dir, monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["prog", *OPTIONS, *extra, "--output-dir", str(out_dir)])
    main()
    return pd.read_csv(out_dir / "run_raw_results.csv")


@pytest.mark.parametrize("mode", ["last", "prefix"])
def test_same_results_for_every_model(tmp_path, monkeypatch, mode):
    extra = ["--train-case-mode", mode, "--eval-case-mode", mode]
    expected = run(original.main, tmp_path / "original", monkeypatch, extra)
    actual = run(cli.main, tmp_path / "package", monkeypatch, extra)
    assert len(actual) == 9
    pd.testing.assert_frame_equal(actual, expected)


def test_last_item_targets_run_end_to_end(tmp_path, monkeypatch):
    results = run(cli.main, tmp_path, monkeypatch, ["--target-mode", "last-item"])
    assert results["HR@50"].between(0, 1).all()
