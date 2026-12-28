# Contributing

Please open an issue to report a problem or suggest a change.

To work on the code:

```bash
pip install -e ".[dev]"
ruff check . && ruff format .
pytest
```

- Never commit real reader data. Use the made-up sample in tests.
- Do not edit `paper_scripts/`. It is the unchanged reference.
- If a change alters results, put it behind an option and note it in `CHANGELOG.md`.

The rest of this page explains these rules and the checks that back them up.

## The package must keep matching the original scripts

The package exists so that the published method can be run, read and reused. With its default settings, its results are the results of `paper_scripts/perspect_exact_case_modes.py`. Two tests guard this:

- `tests/test_matches_paper_script.py` runs the package and the original script on the same small data and compares every number.
- `tests/test_matches_paper_source.py` compares the code itself: every function and class in `src/perspect` has to be the same as in the original script, apart from formatting and from a short list of intended changes in that file.

So a change inside a function fails the second test until you add the function to that list with a reason. That is the moment to decide whether results can change. If they can, the change needs an option, and the original behavior has to stay the default, as with `--target-mode`.

## Set up

```bash
git clone https://github.com/ppourashraf/perspect-news-recommendation.git
cd perspect-news-recommendation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install        # optional: run the linter on every commit
```

## Check your change

| Command | What it does |
|---|---|
| `make test` | All tests, including short end-to-end runs of every command |
| `make test-fast` | Unit tests only |
| `make lint` | Lint and check the formatting |
| `make format` | Apply the formatter and the safe lint fixes |
| `make sample` | The quick start from the README |

Without `make`, the commands behind these targets are `pytest`, `pytest -m "not slow"`, `ruff check .`, `ruff format --check .` and `ruff format .`.

GitHub runs the linter and the tests on every pull request and every push to `main`, against the oldest and the newest supported library versions. To try the oldest versions yourself:

```bash
pip install -e ".[dev]" -c tests/constraints-oldest.txt
```

## Tests

- Put tests in `tests/`, named after what they check. `tests/conftest.py` has fixtures for the prepared made-up sample (`sample`) and for small hand-written click logs (`make_clicks`).
- Mark anything that trains a model for more than a moment with `@pytest.mark.slow`.
- Tests must not need real data. Never add real click logs, reader identifiers or results to the repository, to a test, or to an issue. `.gitignore` keeps every CSV except the made-up sample out.

## Keep the written facts in step

`tests/test_project_consistency.py` checks these, so the tests tell you what you forgot:

- A new or changed command-line option goes into [docs/cli.md](docs/cli.md).
- A change to the supported library versions goes into `pyproject.toml` and `tests/constraints-oldest.txt`.
- A release changes the version in `pyproject.toml`, `src/perspect/__init__.py` and `CITATION.cff`, and adds a section to `CHANGELOG.md`.

## Pull requests

1. Branch from `main`.
2. Make sure `make lint` and `make test` pass.
3. Add a line to `CHANGELOG.md`.
4. Describe what changed and why. If results can change, say so first.

Everyone taking part is expected to follow the [code of conduct](.github/CODE_OF_CONDUCT.md).
