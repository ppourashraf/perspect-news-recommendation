"""Facts that are written down in more than one place must agree.

The version appears in pyproject.toml, in the package, in CITATION.cff and in
CHANGELOG.md. The supported library versions appear in pyproject.toml and in
the constraints file that CI tests against. Command-line options appear in the
code and in the docs.
"""

import argparse
import importlib
import importlib.metadata
import re
import sys
from pathlib import Path

import pytest

import perspect
from perspect import cli, diagnostics

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

# Module that builds each command's options, and a command line it accepts.
# perspect-diagnostics has two required options; the others parse an empty command line.
COMMANDS = {
    "`perspect-train`": ("perspect.cli", []),
    "`perspect-diagnostics`": ("perspect.diagnostics", ["--dataset", "synthetic", "--out-dir", "unused"]),
    "`scripts/make_sample_data.py`": ("make_sample_data", []),
}
ORIGINAL_SCRIPTS = {
    "perspect_exact_case_modes": [],
    "perspect_exact_csc_cspc": [],
    "perspect_jsd_diagnostics": ["--dataset", "synthetic", "--out-dir", "unused"],
}
REAL_PARSE_ARGS = argparse.ArgumentParser.parse_args


class StopAfterParsing(Exception):
    """Raised in place of the work a script would do once its options are parsed."""


def read_pyproject(repo_root: Path) -> dict:
    return tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))


def requirement_lines(path: Path) -> list[str]:
    lines = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


def parser_of(module_name: str, argv: list[str], monkeypatch) -> argparse.ArgumentParser:
    """The argparse parser a module builds, captured without changing the module."""
    captured = {}

    def capture(self, args=None, namespace=None):
        captured["parser"] = self
        return REAL_PARSE_ARGS(self, argv, namespace)

    def stop(*args, **kwargs):
        raise StopAfterParsing

    module = importlib.import_module(module_name)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    if hasattr(module, "parse_args"):
        module.parse_args()
    else:
        # make_sample_data.py builds its parser inside main(), which goes on to generate data.
        monkeypatch.setattr(module, "make_sample", stop)
        with pytest.raises(StopAfterParsing):
            module.main()
    return captured["parser"]


def option_defaults(parser: argparse.ArgumentParser, repo_root: Path) -> dict[str, str]:
    """Each option and its default, written the way docs/cli.md writes it."""
    defaults = {}
    for action in parser._actions:
        if not action.option_strings or action.dest == "help":
            continue
        if action.required:
            text = "required"
        elif isinstance(action, argparse._StoreTrueAction):
            text = "off"
        elif isinstance(action.default, list):
            text = " ".join(str(value) for value in action.default)
        elif isinstance(action.default, Path):
            text = action.default.relative_to(repo_root).as_posix()
        elif action.default == "":
            text = "(none)"
        else:
            text = str(action.default)
        defaults[action.option_strings[0]] = text
    return defaults


def documented_options(repo_root: Path) -> dict[str, dict[str, str]]:
    """Options and defaults from the tables of docs/cli.md, grouped by command (second-level heading)."""
    commands: dict[str, dict[str, str]] = {}
    heading = None
    for line in (repo_root / "docs" / "cli.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
        row = re.match(r"\| `(--[a-z0-9-]+)[^`]*` \| ([^|]+) \|", line)
        if row:
            commands.setdefault(heading, {})[row.group(1)] = row.group(2).strip().strip("`")
    return commands


# ---------------------------------------------------------------------------
# Version, dependencies and tools
# ---------------------------------------------------------------------------


def test_version_is_the_same_everywhere(repo_root):
    version = read_pyproject(repo_root)["project"]["version"]
    assert perspect.__version__ == version
    assert importlib.metadata.version("perspect-news-recommendation") == version

    citation = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^version: \"?([^\"\n]+)\"?$", citation, flags=re.M).group(1) == version

    changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[?{re.escape(version)}\b", changelog, flags=re.M), "no CHANGELOG section for this version"


def test_oldest_versions_file_pins_exactly_the_declared_lower_bounds(repo_root):
    declared = read_pyproject(repo_root)["project"]["dependencies"]
    pinned = requirement_lines(repo_root / "tests" / "constraints-oldest.txt")
    assert sorted(pinned) == sorted(dep.replace(">=", "==") for dep in declared)


def test_lint_tool_version_is_pinned_identically_for_pre_commit(repo_root):
    dev_tools = read_pyproject(repo_root)["project"]["optional-dependencies"]["dev"]
    (ruff_pin,) = [tool for tool in dev_tools if tool.startswith("ruff==")]
    pre_commit = (repo_root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    hook_version = re.search(r"ruff-pre-commit\n\s+rev: v([\d.]+)", pre_commit).group(1)
    assert ruff_pin == f"ruff=={hook_version}"


def test_installed_commands_point_at_the_package():
    commands = {
        entry.name: entry.load()
        for entry in importlib.metadata.entry_points(group="console_scripts")
        if entry.name.startswith("perspect-")
    }
    assert commands == {"perspect-train": cli.main, "perspect-diagnostics": diagnostics.main}


# ---------------------------------------------------------------------------
# Command-line options and documentation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_reference_lists_every_option_with_its_default(command, repo_root, monkeypatch):
    module_name, argv = COMMANDS[command]
    actual = option_defaults(parser_of(module_name, argv, monkeypatch), repo_root)
    assert documented_options(repo_root)[command] == actual


def test_every_option_mentioned_in_the_docs_exists(repo_root, monkeypatch):
    known = {"--help"}
    for module_name, argv in [*COMMANDS.values(), *ORIGINAL_SCRIPTS.items()]:
        known |= set(option_defaults(parser_of(module_name, argv, monkeypatch), repo_root))

    documents = [repo_root / name for name in ("README.md", "CONTRIBUTING.md", "Makefile")]
    documents += sorted((repo_root / "docs").glob("*.md")) + sorted((repo_root / "scripts").glob("*.sh"))
    documents += [repo_root / "sample_data" / "README.md", repo_root / "paper_scripts" / "README.md"]
    for document in documents:
        text = document.read_text(encoding="utf-8")
        # Options of our own commands only: skip the flags of pip, pytest and other tools.
        lines = [line for line in text.splitlines() if not re.search(r"\b(pip|pytest|ruff|git|uv)\b", line)]
        mentioned = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", "\n".join(lines)))
        unknown = sorted(mentioned - known)
        assert unknown == [], f"{document.name} mentions options that no command accepts: {unknown}"


def test_every_file_path_mentioned_in_the_docs_exists(repo_root):
    documents = [repo_root / name for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md")]
    documents += sorted((repo_root / "docs").glob("*.md"))
    documents += [repo_root / "sample_data" / "README.md", repo_root / "paper_scripts" / "README.md"]
    pattern = r"`((?:scripts|docs|tests|paper_scripts|sample_data|src/perspect|\.github)/[\w./-]+\.\w+)`"
    for document in documents:
        for path in re.findall(pattern, document.read_text(encoding="utf-8")):
            assert (repo_root / path).exists(), f"{document.name} mentions {path}, which does not exist"


def test_csv_dataset_requires_a_path(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["perspect-train", "--dataset", "csv"])
    with pytest.raises(ValueError, match="--csv-path is required"):
        cli.parse_args()


def test_metric_cutoffs_are_fixed(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["perspect-train"])
    assert cli.parse_args().top_k_list == [1, 5, 10, 20, 50]


def test_training_targets_follow_the_original_scripts_by_default_and_last_item_is_available(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["perspect-train"])
    assert cli.parse_args().target_mode == "last-column"
    monkeypatch.setattr(sys, "argv", ["perspect-train", "--target-mode", "last-item"])
    assert cli.parse_args().target_mode == "last-item"
