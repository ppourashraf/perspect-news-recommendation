# Running the paper's experiments

The numbers in the paper come from the original runs on a GPU server, made with the scripts in `paper_scripts/`. The tests check that the package gives the same results as the main original script on small made-up data. `run_ebnerd.sh` uses the package with its default settings, and `run_synthetic.sh` calls an original script.

## EB-NeRD

The dataset is not included. Get it from its publisher under its own terms, convert it to the [data format](data_format.md), and run:

```bash
bash scripts/run_ebnerd.sh path/to/clicks.csv
```

The paper's locality labels came from a language model that classified each article as about Denmark or not. That labeling code and the labels are not included.

## Synthetic Syracuse

```bash
bash scripts/run_synthetic.sh
```

The script generates this data itself from overall shares of topics and local stories. It contains no Syracuse.com articles or reader records. The original notes list the earlier script, `paper_scripts/perspect_exact_csc_cspc.py`, for this experiment, so `run_synthetic.sh` calls that one.

## Differences to expect

- The paper reports one random seed. Use `--seeds 42 43 44` to see how much results vary.
- Library versions and hardware can change the numbers.

## Output files

`perspect-train` writes to `--output-dir`. Every name starts with `--out-prefix`.

| File | Contents |
|---|---|
| `<prefix>_raw_results.csv` | One row per seed and model: `Seed`, `Model`, `HR@k` and `NDCG@k` for k = 1, 5, 10, 20, 50, and `MRR`. |
| `<prefix>_mean_std_results.csv` | Mean and standard deviation over the seeds for each model (`HR@10_mean`, `HR@10_std`, …). With a single seed the `_std` columns are empty. |
| `<prefix>_paired_ttests.csv` | One row per pair of models and cutoff k: both means of HR@k, the t statistic, the p-value, whether p < 0.05, and which model is ahead. Pairs with identical hits are left out. |
| `<prefix>_config.json` | Every option of the run, including the defaults that were not typed. |

The same tables are printed while the command runs, together with the loss of every epoch.

`perspect-diagnostics` writes to `--out-dir`.

| File | Contents |
|---|---|
| `jsd_report.md` | A short summary. Read this first. |
| `jsd_summary.json` | Every number of the run in one file. |
| `jsd_global_context.csv` | How different the topic mix of local and non-local clicks is (Jensen-Shannon divergence, total variation, entropy), for the training days, the test days and both. |
| `jsd_user_train.csv`, `jsd_user_test.csv` | The same comparison per reader, for readers with at least `--min-user-local` local and `--min-user-nonlocal` non-local clicks. |
| `jsd_persona_train.csv`, `jsd_persona_test.csv` | The same comparison per persona. |
| `jsd_train_eval_shift.csv` | How far the topics and localities of evaluation targets drift from those of training targets. |
| `specialist_support_train_targets.csv` | Number of training examples for each topic and locality pair, which is the data each specialist would get. |
| `eval_cases_by_user_jsd_bucket.csv` | Evaluation cases grouped by how different their reader's local and non-local topics are. |
| `train_target_cases_sample_or_full.csv`, `eval_target_cases_sample_or_full.csv` | One row per training example and per evaluation case. |

Four of these files contain reader identifiers. See [privacy](data_format.md#privacy).

## Randomness

Each seed in `--seeds` sets Python's, NumPy's and PyTorch's random generators. The personas, the persona batches, the evaluation candidates and the Meta-Fusion training examples are all derived from it.

- **Same seed, same machine, same library versions, CPU: identical numbers.** The tests check this (`tests/test_end_to_end.py`).
- **Different library versions: slightly different numbers.** In the quick start on the made-up sample, going from the oldest to the newest supported versions moved individual metrics by up to about 0.05. Compare models within one environment.
- **GPU runs are not bit-for-bit repeatable.** `seed_all()` leaves cuDNN's benchmark mode on and does not request deterministic algorithms.
- **All models of a run share one stream of random numbers**, in this order: STAMP, CL4SRec, Transformer, the specialists, Meta-Fusion, Simple Neural Fusion, CSC, CSPC, persona feature. Leaving a model out with `--only-perspective`, `--skip-transformer` or `--skip-meta` therefore changes the starting weights, and the scores, of every model trained after it. `--skip-ensemble` and `--skip-persona-feature` leave the other models' scores untouched. To compare with a full run, run everything.

## Running time

The quick start on the sample takes about two minutes on a 4-core CPU. The full experiments were run on a GPU server and take much longer. The steps that dominate on larger data:

| Step | Why it is slow | What helps for a quick look |
|---|---|---|
| Synthetic data | The generator handles one click at a time. | Smaller `--n-synth-users`, `--n-synth-items` and `--n-synth-sessions`. |
| Meta-Fusion | It scores every candidate with every specialist separately, for training and for evaluation. | `--meta-max-cases`, or `--skip-meta`. |
| Evaluation | Cases are scored one at a time. | `--max-eval-cases`. |

These options change what is computed, so use them for trying things out, not for numbers you want to compare with the paper.

## Tested versions

The tests run on every change against both ends of the supported range:

| | Python | NumPy | pandas | SciPy | scikit-learn | PyTorch |
|---|---|---|---|---|---|---|
| Oldest supported | 3.10 | 1.26.0 | 2.2.0 | 1.13.0 | 1.5.0 | 2.2.0 |
| Newest at the time of writing (December 2026) | 3.14 | 2.5 | 3.1 | 1.18 | 1.10 | 2.16 |

On a machine without a GPU you can install the much smaller CPU build of PyTorch before the package:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

To record exactly what a run used, save the output of `pip freeze` next to its results.

## Notes

These come from the original scripts and are kept, because the package's code is the same.

- `<prefix>_paired_ttests.csv` has no seed column. With several seeds, the rows of each seed follow one another in the order of `--seeds`.
- On pandas 2.x, `perspect-diagnostics` prints one `FutureWarning` about `observed=False`. The output files are the same as on pandas 3, except that `eval_cases_by_user_jsd_bucket.csv` gets an extra row with zero cases for a divergence bucket that no reader falls into.
- `perspect-diagnostics` does not check that `--csv-path` is given with `--dataset csv`, and fails inside pandas if it is missing.
