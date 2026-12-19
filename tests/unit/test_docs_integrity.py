"""Automated documentation and SVG integrity gate executed inside pytest."""

from pathlib import Path

from scripts.check_docs import validate_docs


def test_documentation_links_utf8_and_svg_validity() -> None:
    violations = validate_docs()
    assert not violations, f"Documentation/SVG violations found: {violations}"

    diagrams_dir = Path("docs/diagrams")
    expected_svgs = {
        "01-system-overview.svg",
        "02-adaptive-inference-cascade.svg",
        "03-data-ingestion-and-retrieval.svg",
        "04-latency-optimization.svg",
        "05-streaming-singleflight.svg",
        "06-cloud-infrastructure.svg",
        "07-cost-optimization.svg",
        "08-dataops-mlops-reliability.svg",
        "chart-retrieval-ablation.svg",
        "chart-streaming-and-stampede.svg",
        "chart-finops-monthly-cost.svg",
    }
    actual_svgs = {p.name for p in diagrams_dir.glob("*.svg")}
    assert expected_svgs.issubset(actual_svgs)
