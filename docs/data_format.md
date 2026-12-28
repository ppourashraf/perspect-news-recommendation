# Data format

Provide a CSV file with one row per click. See [`sample_data/sample_clicks.csv`](../sample_data/sample_clicks.csv).

| Column | Required | Meaning |
|---|---|---|
| `user_id` | yes | Reader identifier. Use a pseudonymous one. |
| `article_id` | yes | Article identifier |
| `timestamp` | yes | Time of the click |
| `category` | yes | Topic of the article |
| `local_global` | recommended | `local` or `non-local`. Without it, every article gets the same placeholder label and locality has no effect. |
| `session_id` | optional | Reading session. Without it, one reader's clicks on one day form a session. |

- Days with only one click from a reader are dropped.
- Only the 10 most common topics are kept. Change this with `--top-categories`.
- Lower `--batch-size` for small datasets, because a specialist needs at least one full batch of examples.

Column order does not matter, and extra columns are ignored. `user_id` is read as text. `timestamp` can be in any format that `pandas.to_datetime` understands, for example `2025-01-01 18:03:00`.

`perspect-train` treats each distinct `local_global` value as one locality, whatever it is called. `perspect-diagnostics` compares exactly the two values `local` and `non-local`, so use those spellings if you want its tables.

## How a click log is prepared

In this order:

1. **Keep the most common topics.** Only the `--top-categories` topics with the most clicks in the file are kept. `--top-categories 0` keeps everything.
2. **Drop thin reader-days.** A reader's clicks on a day are removed if there are fewer than `--min-session-length` (default 2) of them. This step always works per reader and day, also when the data has a `session_id`.
3. **Number articles and readers.** Articles get the ids 1, 2, 3, … in order of first appearance. Id 0 is padding, and the id after the last article is the mask used for augmented views.
4. **Split by date.** The days that still have clicks are sorted. The first `--n-train-days` are for training, the next `--n-test-days` for testing, and later days are not used. The day of a click is the calendar date of its timestamp as written in the file.
5. **Assign personas, build examples and evaluation cases.** See [implementation details](implementation.md).

Two consequences are worth knowing:

- **Articles first clicked on a test day cannot be scored as targets.** They have no trained embedding. Test clicks on such articles are not evaluated, and the run prints how many there were (`invalid_target_not_train`).
- **A specialist needs data.** A topic and locality pair gets a specialist only if it has at least `--batch-size` training examples. The run prints every pair it skips.

## The made-up sample

[`sample_data/README.md`](../sample_data/README.md) describes what the sample contains and how `scripts/make_sample_data.py` generates it.

## Synthetic data

`--dataset synthetic` builds a click log inside the program (`make_synthetic_df`), from overall shares of topics and local stories. It contains no Syracuse.com articles or reader records.

- **Articles.** `--n-synth-items` articles: 15% Sports, 65% News and 20% Life and Culture. An article is local with probability 82% (Sports), 75% (News) or 58% (Life and Culture).
- **Readers.** `--n-synth-users` readers, each with one favorite topic. 40% prefer local stories and 30% prefer non-local stories, both strongly (95% of their sessions follow the preference). The remaining 30% prefer a random locality less strongly (75%).
- **Sessions.** `--n-synth-sessions` sessions. Each belongs to a random reader and lies on a random day, starts between 06:00 and 21:00, and has between `--min-session-length` and `--max-len` clicks five minutes apart. A session follows its reader's favorite topic and locality with the probability above, and otherwise a random topic and locality.

The log has no `session_id` column, so all of a reader's sessions on one day are merged into one session.

The generator's reader types are written to the column `true_persona_generator` and never used by any model. Personas are always estimated from behavior with k-means, as for real data.

Generating the default log (500,000 sessions) is slow, because the generator works one click at a time: it took about 35 minutes on one CPU core when this page was written. For a quick look, lower `--n-synth-users`, `--n-synth-items` and `--n-synth-sessions`.

## If something goes wrong

| Message | Cause and fix |
|---|---|
| `CSV is missing required columns` | The header must contain `user_id`, `article_id`, `timestamp` and `category`, spelled exactly so. |
| `Not enough dates` | The file has fewer days with clicks than `--n-train-days` plus one day for testing. Lower `--n-train-days`. |
| `No specialists were trained` | No topic and locality pair has `--batch-size` training examples. Lower `--batch-size`. |
| `Not enough train items for 99 negatives` | Fewer than 100 different articles were clicked on the training days. Lower `--n-negatives`. |
| `Requested CUDA but CUDA is not available` | Not an error: the run continues on the CPU. |
| `Failed to initialize NumPy` or `Could not infer dtype of numpy.float32` | PyTorch 2.2 cannot work with NumPy 2. Upgrade PyTorch with `pip install -U torch`. |

## Privacy

The code runs on your machine and does not send data anywhere. The main experiment saves only scores and settings. The diagnostics also save per-reader files (`jsd_user_*.csv` and `*_target_cases_*.csv`), so do not share those if your data is private. `.gitignore` keeps `data/`, `outputs/`, and CSV files other than the sample out of the repository.
