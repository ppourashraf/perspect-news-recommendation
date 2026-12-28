# Changelog

## 0.1.0 (December 2026)

- Organized the original research scripts into the `perspect` package.
- Kept the original scripts in `paper_scripts/` and added tests that compare the package with them, by running both on small data and function by function.
- Added `--target-mode`, which chooses where the training target is read from. The default, `last-column`, is the behavior of the original scripts.
- Removed the `--weight-decay` and `--grad-clip` options, which had no effect in the original scripts.
- Added a made-up sample dataset and the script that generates it.
- Added documentation: how the method works, implementation details with the formulas, the data format, a command-line reference, and how to run the paper's experiments.
- Added automatic tests. They run on GitHub against the oldest and the newest supported library versions.
- Added an MIT license, a contribution guide, a code of conduct, a security policy, issue forms, a pull-request template, a `Makefile`, pre-commit hooks and editor settings.
