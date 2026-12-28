# PerSpect

[![Tests](https://github.com/ppourashraf/perspect-news-recommendation/actions/workflows/tests.yml/badge.svg)](https://github.com/ppourashraf/perspect-news-recommendation/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3774935.3812713-blue)](https://doi.org/10.1145/3774935.3812713)

PerSpect recommends the next news article in a reading session, taking into account that people read local and non-local news differently. This is the research code for:

> Payam Pourashraf, Masoud Mansoury, and Bamshad Mobasher. 2026. **PerSpect: Perspective-aware Contrastive Learning for Hybrid News Recommendation.** In *34th ACM Conference on User Modeling, Adaptation and Personalization (UMAP '26)*, Gothenburg, Sweden. https://doi.org/10.1145/3774935.3812713

## The idea

```mermaid
flowchart LR
    A[Reading session] --> B[Local sports specialist]
    A --> C[Non-local sports specialist]
    A --> D[Other topic and locality specialists]
    B --> E[Learned fusion]
    C --> E
    D --> E
    E --> F[Next article]
```

A separate small model, or specialist, is trained for each topic and locality. Contrastive learning then teaches the specialists to agree on the same session (**CSC**, the main method) and, as an exploratory extension, on sessions from readers with similar habits (**CSPC**). See [how it works](docs/method.md).

## Quick start

You need Python 3.10 or newer. No GPU is required for the sample.

```bash
git clone https://github.com/ppourashraf/perspect-news-recommendation.git
cd perspect-news-recommendation
python -m venv .venv && source .venv/bin/activate
pip install -e .
bash scripts/run_sample.sh
```

This takes about two minutes on a 4-core CPU, prints a comparison of all models, and saves it in `outputs/sample`. The sample data is entirely made up, so its scores are not research results.

## Use your own data

Prepare a CSV file with `user_id`, `article_id`, `timestamp`, `category`, and `local_global` columns ([details](docs/data_format.md)), then run:

```bash
perspect-train --dataset csv --csv-path clicks.csv \
  --n-train-days 21 --n-test-days 7 \
  --train-case-mode prefix --eval-case-mode prefix \
  --target-mode last-item --output-dir outputs/mine
```

To measure how much readers' local and non-local interests differ:

```bash
perspect-diagnostics --dataset csv --csv-path clicks.csv \
  --n-train-days 21 --n-test-days 7 --out-dir outputs/mine_diagnostics
```

Your data stays on your machine.

## Repository layout

```text
src/perspect/     The Python package
scripts/          Ready-to-run experiments and the sample data generator
sample_data/      Small made-up dataset
docs/             Method, data format, command-line reference, paper experiments
tests/            Automatic tests
paper_scripts/    The original research scripts, unchanged
```

## Documentation

| Page | What it covers |
|---|---|
| [How it works](docs/method.md) | The method in six steps, the models that are compared, where each part is in the code |
| [Implementation details](docs/implementation.md) | Formulas for the encoder, the fusion layer and the CSC and CSPC losses; exact settings of the baselines and the evaluation |
| [Data format](docs/data_format.md) | Input columns, how a click log is prepared, synthetic data, error messages, privacy |
| [Command-line reference](docs/cli.md) | Every option of every command with its default |
| [Running the paper's experiments](docs/reproducing.md) | The run scripts, output files, what can change the numbers, running time |

## Development

```bash
pip install -e ".[dev]"   # the package, plus pytest, ruff and pre-commit
pytest                    # all tests, about two minutes
pytest -m "not slow"      # without the end-to-end runs: about ten seconds
ruff check . && ruff format --check .
```

`make test`, `make test-fast` and `make lint` run the same commands. The tests also run on GitHub for every pull request and every push to `main`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Data

The repository contains only the made-up sample. EB-NeRD and Syracuse.com data are not included. See [running the paper's experiments](docs/reproducing.md).

## Citation

```bibtex
@inproceedings{pourashraf2026perspect,
  title     = {PerSpect: Perspective-aware Contrastive Learning for Hybrid News Recommendation},
  author    = {Pourashraf, Payam and Mansoury, Masoud and Mobasher, Bamshad},
  booktitle = {34th ACM Conference on User Modeling, Adaptation and Personalization (UMAP '26)},
  year      = {2026},
  doi       = {10.1145/3774935.3812713}
}
```

`CITATION.cff` holds the same reference, so GitHub offers it under "Cite this repository".

## License

The code is released under the [MIT License](LICENSE).
