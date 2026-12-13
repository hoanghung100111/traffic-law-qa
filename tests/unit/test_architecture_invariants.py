"""AST enforcement of Hexagonal dependency direction, relative imports, and cycle freedom."""

import ast
import sys
from pathlib import Path

BANNED_FILENAMES = {"utils.py", "helpers.py", "common.py", "misc.py"}
STDLIB_MODULES = sys.stdlib_module_names
SRC_PKG = Path(__file__).resolve().parents[2] / "src" / "traffic_law_qa"


def _iter_source_files() -> list[Path]:
    return sorted(SRC_PKG.rglob("*.py"))


def _module_name_for_path(path: Path) -> str:
    rel = path.relative_to(SRC_PKG.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_imports(path: Path, tree: ast.Module) -> list[str]:
    """Resolve both absolute and relative imports into canonical module names."""
    current_mod = _module_name_for_path(path)
    package_parts = (
        current_mod.split(".") if path.name == "__init__.py" else current_mod.split(".")[:-1]
    )
    resolved: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = package_parts[: len(package_parts) - up] if up > 0 else package_parts
                if node.module:
                    resolved.append(".".join([*base_parts, node.module]))
                else:
                    for alias in node.names:
                        resolved.append(".".join([*base_parts, alias.name]))
            elif node.module:
                resolved.append(node.module)
    return resolved


def test_clean_code_no_banned_dump_modules_and_no_print() -> None:
    """Reject vague grab-bag module names and stray print() calls in library code."""
    for path in _iter_source_files():
        assert path.name not in BANNED_FILENAMES, f"Banned grab-bag filename: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc = ast.get_docstring(tree)
        assert doc is not None and doc.strip(), f"Missing module docstring in {path}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"Forbidden print() call in {path}"


def test_hexagonal_dependency_direction_including_relative_imports() -> None:
    """Enforce inward-only dependencies across domain, ports, application, adapters, and CLI."""
    for path in (SRC_PKG / "domain").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _resolve_imports(path, tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith("traffic_law_qa.domain"), (
                    f"Domain layer leaked outer import {mod} in {path}"
                )
            else:
                assert top in STDLIB_MODULES, (
                    f"Domain layer imported third-party package {mod} in {path}"
                )

    for path in (SRC_PKG / "ports").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _resolve_imports(path, tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith(("traffic_law_qa.domain", "traffic_law_qa.ports")), (
                    f"Ports layer leaked outer import {mod} in {path}"
                )
            else:
                assert top in STDLIB_MODULES, f"Ports imported third-party lib {mod} in {path}"

    for path in (SRC_PKG / "application").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _resolve_imports(path, tree):
            top = mod.split(".")[0]
            if top == "traffic_law_qa":
                assert mod.startswith(
                    (
                        "traffic_law_qa.domain",
                        "traffic_law_qa.ports",
                        "traffic_law_qa.application",
                    )
                ), f"Application layer leaked infra import {mod} in {path}"
            else:
                assert top in STDLIB_MODULES, (
                    f"Application layer imported third-party package {mod} in {path}"
                )

    for path in (SRC_PKG / "adapters").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _resolve_imports(path, tree):
            if mod.startswith("traffic_law_qa."):
                assert mod.startswith(
                    (
                        "traffic_law_qa.domain",
                        "traffic_law_qa.ports",
                        "traffic_law_qa.adapters",
                    )
                ), f"Adapter illegally imported {mod} in {path}"

    cli_path = SRC_PKG / "cli.py"
    cli_tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    for mod in _resolve_imports(cli_path, cli_tree):
        if mod.startswith("traffic_law_qa"):
            assert mod in {
                "traffic_law_qa",
                "traffic_law_qa.ablation_runner",
                "traffic_law_qa.bootstrap",
                "traffic_law_qa.operations",
                "traffic_law_qa.config",
                "traffic_law_qa.config.loader",
            }, f"CLI imported forbidden internal module {mod}"


def test_no_circular_module_dependencies() -> None:
    """Detect any circular import cycle among internal traffic_law_qa modules via DFS."""
    all_files = _iter_source_files()
    known_modules = {_module_name_for_path(p) for p in all_files}
    graph: dict[str, set[str]] = {m: set() for m in known_modules}

    for path in all_files:
        src_mod = _module_name_for_path(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for target in _resolve_imports(path, tree):
            if target in known_modules and target != src_mod:
                graph[src_mod].add(target)

    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str, stack: list[str]) -> None:
        visiting.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt in visiting:
                cycle = " -> ".join([*stack[stack.index(nxt) :], nxt])
                raise AssertionError(f"Circular dependency detected: {cycle}")
            if nxt not in visited:
                dfs(nxt, [*stack, nxt])
        visiting.remove(node)
        visited.add(node)

    for module in sorted(known_modules):
        if module not in visited:
            dfs(module, [module])
