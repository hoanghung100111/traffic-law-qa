"""Automated AST enforcement of Hexagonal Layer Isolation plus Clean Code rules."""

import ast
import sys
from pathlib import Path

BANNED_FILENAMES = {"utils.py", "helpers.py", "common.py", "misc.py"}
STDLIB_MODULES = sys.stdlib_module_names


def _iter_source_files() -> list[Path]:
    src_root = Path(__file__).resolve().parents[2] / "src" / "traffic_law_qa"
    return sorted(src_root.rglob("*.py"))


def _imported_roots(tree: ast.Module) -> list[str]:
    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.append(node.module)
    return roots


def test_clean_code_docstrings_banned_names_and_no_print() -> None:
    for path in _iter_source_files():
        assert path.name not in BANNED_FILENAMES, f"Banned filename: {path}"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 320, f"File exceeds single-responsibility size ceiling: {path}"

        tree = ast.parse("\n".join(lines), filename=str(path))
        doc = ast.get_docstring(tree)
        assert doc is not None and doc.strip(), f"Missing module docstring in {path}"
        lowered = f" {doc.lower()} "
        assert " and " not in lowered and " và " not in lowered, (
            f"Module docstring violates Rule XI ('and'/'và' forbidden) in {path}: {doc!r}"
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"Forbidden print() call in {path}"


def test_hexagonal_dependency_direction_invariants() -> None:
    src_pkg = Path(__file__).resolve().parents[2] / "src" / "traffic_law_qa"

    for path in (src_pkg / "domain").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _imported_roots(tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith("traffic_law_qa.domain"), (
                    f"Domain layer leaked outer import {mod} in {path}"
                )
            else:
                assert top in STDLIB_MODULES, (
                    f"Domain layer imported third-party package {mod} in {path}"
                )

    for path in (src_pkg / "ports").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _imported_roots(tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith(("traffic_law_qa.domain", "traffic_law_qa.ports")), (
                    f"Ports layer leaked outer import {mod} in {path}"
                )
            else:
                assert top in STDLIB_MODULES, f"Ports imported third-party lib {mod} in {path}"

    for path in (src_pkg / "application").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _imported_roots(tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith(
                    ("traffic_law_qa.domain", "traffic_law_qa.ports", "traffic_law_qa.application")
                ), f"Application layer leaked infra import {mod} in {path}"
            else:
                assert top in STDLIB_MODULES, (
                    f"Application layer imported third-party package {mod} in {path}"
                )

    for path in (src_pkg / "adapters").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _imported_roots(tree):
            if mod.startswith("traffic_law_qa."):
                assert mod.startswith(
                    ("traffic_law_qa.domain", "traffic_law_qa.ports", "traffic_law_qa.adapters")
                ), f"Adapter illegally imported {mod} in {path}"

    cli_tree = ast.parse((src_pkg / "cli.py").read_text(encoding="utf-8"))
    for mod in _imported_roots(cli_tree):
        if mod.startswith("traffic_law_qa"):
            assert mod in {
                "traffic_law_qa",
                "traffic_law_qa.ablation_runner",
                "traffic_law_qa.bootstrap",
                "traffic_law_qa.operations",
                "traffic_law_qa.config",
                "traffic_law_qa.config.loader",
            }, f"CLI imported forbidden internal module {mod}"
