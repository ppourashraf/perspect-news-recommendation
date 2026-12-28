"""The package's code must be the original scripts' code, apart from a short list of intended changes.

test_matches_paper_script.py checks the same promise by running both and
comparing results. That takes a while and only covers the options it runs. This
test compares the code itself and runs in milliseconds: every function and
class in the package has to be the same as the definition of the same name in
the original script. Formatting does not count, because the comparison is made
on the parsed code.
"""

import ast

MAIN_SCRIPT = "paper_scripts/perspect_exact_case_modes.py"
DIAGNOSTICS_SCRIPT = "paper_scripts/perspect_jsd_diagnostics.py"

# Definitions that differ from the original on purpose. Add a name here, with
# the reason, when you change one deliberately.
INTENDED_DIFFERENCES = {
    "collate": "adds target_mode: last-column, the default, keeps the original lines; last-item is new",
    "train_specialists": "takes the collate function, so that target_mode also reaches the specialists",
    "run_one_seed": "passes target_mode on to every data loader",
    "parse_args": "adds --target-mode, drops two options that had no effect, renames the default --out-prefix",
}

# None of these changes the results of the default settings.
# test_matches_paper_script.py checks that by running both.


def definitions(path) -> dict[str, str]:
    """Every top-level function and class of a file, as a formatting-independent dump of its code."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: ast.dump(node) for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)}


def package_definitions(repo_root) -> dict[str, dict[str, str]]:
    modules = sorted((repo_root / "src" / "perspect").glob("*.py"))
    return {module.stem: definitions(module) for module in modules}


def test_package_code_is_the_original_code_except_for_the_listed_changes(repo_root):
    main_script = definitions(repo_root / MAIN_SCRIPT)
    diagnostics_script = definitions(repo_root / DIAGNOSTICS_SCRIPT)

    changed, unknown = set(), set()
    for module, package in package_definitions(repo_root).items():
        original = diagnostics_script if module == "diagnostics" else main_script
        for name, code in package.items():
            if name not in original:
                unknown.add(f"{module}.{name}")
            elif code != original[name]:
                changed.add(name)

    assert unknown == set(), f"Not in the original script: {sorted(unknown)}"
    assert changed == set(INTENDED_DIFFERENCES), (
        "The package differs from the original script in other places than the listed ones. "
        "If that is intended, update INTENDED_DIFFERENCES and CHANGELOG.md."
    )


def test_nothing_from_the_original_scripts_is_left_out(repo_root):
    package = {name for module in package_definitions(repo_root).values() for name in module}
    assert set(definitions(repo_root / MAIN_SCRIPT)) <= package
    assert set(definitions(repo_root / DIAGNOSTICS_SCRIPT)) <= package
