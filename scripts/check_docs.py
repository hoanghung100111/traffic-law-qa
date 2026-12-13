"""Documentation & SVG quality gate (UTF-8, broken relative links, SVG XML validity)."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _iter_markdown_files() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "README.vi.md", ROOT / "AGENTS.md"]
    docs_dir = ROOT / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(docs_dir.rglob("*.md")))
    return [f for f in files if f.is_file()]


def validate_docs() -> list[str]:
    """Return a list of documentation/SVG integrity violations (empty when clean)."""
    errors: list[str] = []
    md_files = _iter_markdown_files()
    for md_path in md_files:
        try:
            text = md_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{md_path.relative_to(ROOT)}: invalid UTF-8 ({exc})")
            continue
        for raw_target in MD_LINK_RE.findall(text):
            target = raw_target.strip()
            if target.startswith("file://") or re.match(r"^[A-Za-z]:[/\\]", target):
                errors.append(
                    f"{md_path.relative_to(ROOT)}: machine-local absolute path '{raw_target}'"
                )
                continue
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                errors.append(f"{md_path.relative_to(ROOT)}: broken relative link '{raw_target}'")

    svg_dir = ROOT / "docs" / "diagrams"
    if svg_dir.is_dir():
        for svg_path in sorted(svg_dir.glob("*.svg")):
            try:
                tree = ET.fromstring(svg_path.read_text(encoding="utf-8"))
                if not tree.tag.endswith("svg"):
                    errors.append(f"{svg_path.relative_to(ROOT)}: root element is not <svg>")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{svg_path.relative_to(ROOT)}: invalid SVG XML ({exc})")
    return errors


def main() -> int:
    violations = validate_docs()
    if violations:
        for item in violations:
            print(f"DOC GATE FAIL: {item}", file=sys.stderr)
        return 1
    print("Documentation & SVG quality gate passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
