# Command-line reference

Every option of every command, with its default. `--help` prints the same list without the explanations.
`tests/test_project_consistency.py` checks that the options and defaults on this page match the code.

- [`perspect-train`](#perspect-train)
- [`perspect-diagnostics`](#perspect-diagnostics)
- [`scripts/make_sample_data.py`](#scriptsmake_sample_datapy)
- [The original scripts](#the-original-scripts)

## `perspect-train`

Trains and compares all models. `python -m perspect` is the same command.

### Data

| Option | Default | Meaning |
|---|---|---|
| `--dataset {synthetic,csv}` | `synthetic` | Generate a synthetic click log, or read one from `--csv-path`. |
| `--csv-path` | (none) | CSV click log in the [data format](data_format.md). Required with `--dataset csv`. |
| `--top-categories` | `10` | Keep only the N most common topics of a CSV log. `0` keeps all of them. Not applied to synthetic data. |
| `--n-synth-users` | `10000` | Readers in the synthetic log. |
| `--n-synth-items` | `10000` | Articles in the synthetic log. |
| `--n-synth-sessions` | `500000` | Sessions in the synthetic log. |

### Split, sessions and examples

| Option | Default | Meaning |
|---|---|---|
| `--n-train-days` | `10` | The first N days with clicks are for training. |
| `--n-test-days` | `3` | The following N days are for testing. Later days are not used. |
| `--min-session-length` | `2` | Reader-days with fewer clicks are dropped, and shorter examples are skipped. |
| `--max-len` | `10` | Longest click history given to a model. Older clicks are cut off. Also the longest session in a synthetic log. |
| `--session-key {auto,user_day,session_id}` | `auto` | What a session is. `auto` uses the `session_id` column when the data has one, otherwise one reader's clicks on one day. |
| `--train-case-mode {last,prefix}` | `last` | `last`: one training example per session, predicting its final click. `prefix`: one example for every click after the first. |
| `--eval-case-mode {last,prefix}` | `last` | The same choice for evaluation cases. |
| `--max-train-prefixes-per-session` | `0` | With `--train-case-mode prefix`, keep only the last N examples of each session. `0` keeps all. |
| `--n-negatives` | `99` | Randomly drawn training-period articles that each evaluation case ranks the true next article against. |
| `--max-eval-cases` | `0` | Evaluate on a random subset of this many cases. `0` uses all. |

### Training

| Option | Default | Meaning |
|---|---|---|
| `--target-mode {last-column,last-item}` | `last-column` | Where the training target is read from in a padded batch. `last-column` reads the last column, as the original scripts do. `last-item` reads each session's own last article. |
| `--epochs` | `5` | Epochs for the baselines and for the fusion models (Simple Neural Fusion, CSC, CSPC, persona feature). |
| `--specialist-epochs` | `5` | Epochs for each specialist. |
| `--fusion-epochs` | `3` | Epochs for the small network of the Meta-Fusion baseline. |
| `--batch-size` | `128` | Batch size. A specialist is trained only if its topic and locality have at least this many examples. |
| `--emb-dim` | `64` | Size of article and session embeddings. |
| `--hidden-dim` | `64` | Feed-forward width of the Transformer baseline. |
| `--proj-dim` | `64` | Size of the contrastive projection in the CL4SRec and Transformer baselines. |
| `--lr` | `0.001` | Adam learning rate for every model. |
| `--device {auto,cpu,cuda}` | `auto` | `auto` uses a GPU when PyTorch finds one. `cuda` falls back to the CPU with a message if there is none. |
| `--seeds` | `42` | One or more random seeds, for example `--seeds 42 43 44`. The whole experiment is repeated for each. |
| `--transformer-heads` | `2` | Attention heads of the Transformer baseline. |
| `--transformer-layers` | `4` | Layers of the Transformer baseline. |
| `--transformer-dropout` | `0.2` | Dropout of the Transformer baseline. |

### Contrastive learning and personas

| Option | Default | Meaning |
|---|---|---|
| `--temperature` | `0.2` | Temperature of every contrastive loss (CL4SRec, Transformer, CSC, CSPC). |
| `--lambda-cl` | `0.1` | Weight of the contrastive term in the CL4SRec and Transformer baselines. |
| `--lambda-csc` | `0.1` | Weight of the CSC loss, in CSC and in CSPC. |
| `--lambda-cspc` | `0.05` | Weight of the CSPC loss. |
| `--n-personas` | `3` | Number of reader personas (k-means clusters fitted on the training days). |
| `--n-samples-per-group` | `4` | CSPC batches are assembled from groups of this many examples with the same persona. |
| `--freeze-specialists` | off | Keep the pre-trained specialists fixed in Simple Neural Fusion, CSC and CSPC, and train only the fusion layer and the classifier. |

### What to run

| Option | Default | Meaning |
|---|---|---|
| `--only-perspective` | off | Skip the STAMP, CL4SRec and Transformer baselines. |
| `--skip-transformer` | off | Skip the Transformer baseline. |
| `--skip-ensemble` | off | Skip the Ensemble baseline. |
| `--skip-meta` | off | Skip the Meta-Fusion baseline. |
| `--skip-persona-feature` | off | Skip the "Fusion + persona feature" diagnostic. |
| `--meta-max-cases` | `20000` | Training examples used to fit Meta-Fusion. Building them is slow, so lower this for quick runs. |

Skipping a model can change the scores of the models trained after it, because all models draw from one
stream of random numbers. See [reproducing.md](reproducing.md#randomness).

### Output

| Option | Default | Meaning |
|---|---|---|
| `--output-dir` | `.` | Folder for the result files. Created if missing. |
| `--out-prefix` | `perspect` | First part of every result file name. |

## `perspect-diagnostics`

Measures how much local and non-local reading differ. Statistics only: no model is trained and no GPU is used.

| Option | Default | Meaning |
|---|---|---|
| `--dataset {csv,synthetic}` | required | Read a CSV click log or generate a synthetic one. |
| `--csv-path` | (none) | CSV click log. Needed with `--dataset csv`. |
| `--out-dir` | required | Folder for the tables and the report. Created if missing. |
| `--n-train-days` | `21` | Training days. Note that this default differs from `perspect-train`. |
| `--n-test-days` | `7` | Test days. Note that this default differs from `perspect-train`. |
| `--top-categories` | `10` | Keep only the N most common topics of a CSV log. |
| `--session-key {auto,user_day,session_id}` | `auto` | What a session is, as above. |
| `--min-session-length` | `2` | Reader-days with fewer clicks are dropped. |
| `--max-len` | `10` | Longest session in the synthetic log. Not used for CSV data. |
| `--train-case-mode {last,prefix}` | `prefix` | How training targets are counted. |
| `--eval-case-mode {last,prefix}` | `prefix` | How evaluation targets are counted. |
| `--n-personas` | `3` | Number of reader personas. |
| `--min-user-local` | `10` | A reader needs at least this many local clicks to get a per-reader divergence. |
| `--min-user-nonlocal` | `10` | The same for non-local clicks. |
| `--n-synth-users` | `10000` | Readers in the synthetic log. |
| `--n-synth-items` | `10000` | Articles in the synthetic log. |
| `--n-synth-sessions` | `500000` | Sessions in the synthetic log. |
| `--seed` | `42` | Random seed for the synthetic log and the personas. |

## `scripts/make_sample_data.py`

| Option | Default | Meaning |
|---|---|---|
| `--n-users` | `150` | Made-up readers. |
| `--n-articles` | `300` | Made-up articles. |
| `--n-days` | `13` | Days covered by the log. |
| `--seed` | `7` | Random seed. |
| `--out` | `sample_data/sample_clicks.csv` | Where to write the CSV. |

The defaults reproduce the committed `sample_data/sample_clicks.csv` exactly.

## The original scripts

The scripts in `paper_scripts/` are unchanged and take almost the same options:

- `perspect_exact_case_modes.py` takes the options of `perspect-train`, with three differences. It has no
  `--target-mode` and always uses `last-column`. It accepts `--weight-decay` and `--grad-clip`, which have no
  effect. Its default `--out-prefix` is `perspect_exact`.
- `perspect_exact_csc_cspc.py` is the earlier version. On top of the differences above, it has no
  `--train-case-mode`, `--eval-case-mode`, `--max-train-prefixes-per-session`, `--max-eval-cases` or
  `--session-key`: it always uses one reader's clicks on one day as a session and predicts only its last click.
- `perspect_jsd_diagnostics.py` takes the options of `perspect-diagnostics`.
