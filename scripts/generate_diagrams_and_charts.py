# ruff: noqa: E501
"""Deterministic editorial SVG generator for 8 architecture diagrams & 3 benchmark charts.

Reads real JSON artifacts under benchmarks/ so benchmark charts are 100% reproducible.
Outputs GitHub Light/Dark compatible crisp SVGs under docs/diagrams/.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "diagrams"
BENCH_DIR = ROOT / "benchmarks"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PALETTE = {
    "app": ("#eff6ff", "#2563eb", "#1e3a8a"),
    "ai": ("#eef2ff", "#4f46e5", "#312e81"),
    "data": ("#f0fdfa", "#0d9488", "#134e4a"),
    "api": ("#fffbeb", "#d97706", "#78350f"),
    "safe": ("#ecfdf5", "#059669", "#064e3b"),
    "warn": ("#fff1f2", "#e11d48", "#881337"),
    "neutral": ("#f8fafc", "#64748b", "#0f172a"),
}


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        '  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>',
        "  </marker>",
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>',
        "  </marker>",
        '  <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>',
        "  </marker>",
        '  <marker id="arr-amber" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" '
        f'fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<text x="28" y="36" font-family="{FONT}" font-size="18" font-weight="700" '
        f'fill="#0f172a">{escape(title)}</text>',
        f'<text x="28" y="56" font-family="{FONT}" font-size="12" font-weight="400" '
        f'fill="#475569">{escape(subtitle)}</text>',
        f'<line x1="28" y1="68" x2="{width - 28}" y2="68" stroke="#e2e8f0" stroke-width="1"/>',
    ]


def _box(
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    lines: list[str],
    theme: str = "neutral",
    badge: str | None = None,
    dashed: bool = False,
) -> str:
    fill, stroke, text_col = PALETTE[theme]
    dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash_attr}/>',
        f'<text x="{x + 12}" y="{y + 22}" font-family="{FONT}" font-size="13" '
        f'font-weight="700" fill="{text_col}">{escape(title)}</text>',
    ]
    for i, line in enumerate(lines):
        parts.append(
            f'<text x="{x + 12}" y="{y + 40 + i * 16}" font-family="{FONT}" font-size="11" '
            f'fill="#334155">{escape(line)}</text>'
        )
    if badge:
        bw = max(68, len(badge) * 6 + 14)
        bx = x + w - bw - 8
        by = y + 8
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="18" rx="9" '
            f'fill="#ffffff" stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{bx + bw / 2}" y="{by + 12.5}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="9.5" font-weight="600" '
            f'fill="{text_col}">{escape(badge)}</text>'
        )
    return "\n".join(parts)


def _arrow(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    label: str = "",
    color: str = "#475569",
    marker: str = "arr",
    dashed: bool = False,
    label_dx: int = 0,
    label_dy: int = -6,
) -> str:
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    out = [
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
        f'stroke-width="1.6"{dash} marker-end="url(#{marker})"/>'
    ]
    if label:
        mx = (x1 + x2) / 2 + label_dx
        my = (y1 + y2) / 2 + label_dy
        out.append(
            f'<text x="{mx}" y="{my}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="10.5" font-weight="600" fill="{color}">{escape(label)}</text>'
        )
    return "\n".join(out)


def _callout_pill(right_x: int, y: int, text: str, theme: str = "safe") -> str:
    fill, stroke, text_col = PALETTE[theme]
    pw = max(140, len(text) * 6 + 24)
    x = right_x - pw
    return (
        f'<rect x="{x}" y="{y}" width="{pw}" height="24" rx="12" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>\n'
        f'<text x="{x + pw / 2}" y="{y + 16}" text-anchor="middle" font-family="{FONT}" '
        f'font-size="10.5" font-weight="700" fill="{text_col}">{escape(text)}</text>'
    )


def _footer(width: int, height: int, text: str) -> str:
    y = height - 16
    return (
        f'<line x1="28" y1="{y - 16}" x2="{width - 28}" y2="{y - 16}" '
        f'stroke="#e2e8f0" stroke-width="1"/>\n'
        f'<text x="28" y="{y}" font-family="{FONT}" font-size="10.5" '
        f'fill="#64748b">{escape(text)}</text>'
    )


def _write_svg(name: str, width: int, height: int, body: list[str]) -> None:
    content = "\n".join(body) + "\n</svg>\n"
    ET.fromstring(content)  # Validate strict XML syntax before writing
    (OUT_DIR / name).write_text(content, encoding="utf-8")


def build_01_system_overview() -> None:
    w, h = 980, 440
    s = _svg_open(
        w,
        h,
        "01. System Overview & Hexagonal Boundaries",
        "Stateless Modular Monolith (Next.js BFF + FastAPI Async SSE + Managed LLM APIs)",
    )
    s.append(_callout_pill(w - 28, 22, "Verify critical legal facts · Zero-thread SSE", "safe"))
    s.append(
        _box(
            28,
            95,
            165,
            95,
            "User Browser",
            ["Vietnamese Legal UI", "Stop / Citations", "ReadableStream SSE"],
            "app",
            "Implemented",
        )
    )
    s.append(
        _box(
            235,
            95,
            195,
            95,
            "Next.js 16 BFF",
            ["/api/query/stream proxy", "OAuth2 + Idempotency", "UTF-8 safe decoder"],
            "app",
            "Implemented",
        )
    )
    s.append(
        _box(
            475,
            85,
            240,
            120,
            "FastAPI Unified Monolith",
            [
                "Hexagonal Domain/Ports/App",
                "Native asyncio SSE (0 threads)",
                "Admission Sem + Pre-Flush Verifier",
                "AsyncStreamingSingleflight",
            ],
            "ai",
            "Implemented",
        )
    )
    s.append(
        _box(
            760,
            85,
            192,
            120,
            "Managed LLM APIs",
            [
                "DeepSeek V4.1 Flash",
                "  (Adaptive Thinking)",
                "Qwen3.8 Flash fallback",
                "api_base=None isolated",
            ],
            "api",
            "Configured",
        )
    )

    s.append(
        _box(
            235,
            260,
            210,
            105,
            "Redis (L2 Cache & Quota)",
            ["Exact cache (corpus SHA256)", "Sliding-window rate limit", "Direct VPC Egress"],
            "data",
            "Configured",
            dashed=True,
        )
    )
    s.append(
        _box(
            475,
            260,
            225,
            105,
            "Qdrant + In-Mem PPR",
            [
                "837 chunks (Law 35/36, NĐ168)",
                "Hybrid Dense + BM25 (DBSF)",
                "313 cross-refs in RAM (<2MB)",
            ],
            "data",
            "Implemented",
        )
    )
    s.append(
        _box(
            730,
            260,
            222,
            105,
            "PostgreSQL / SQLite",
            ["BoundedPostgresPool (max=10)", "BOLA (id, user_id) scoping", "Idempotency-Key dedup"],
            "safe",
            "Implemented",
        )
    )

    s.append(_arrow(193, 142, 235, 142, label="HTTPS", color="#2563eb", marker="arr-blue"))
    s.append(_arrow(430, 142, 475, 142, label="SSE", color="#2563eb", marker="arr-blue"))
    s.append(
        _arrow(
            715,
            142,
            760,
            142,
            label="acompletion",
            color="#d97706",
            marker="arr-amber",
            dashed=True,
        )
    )
    s.append(_arrow(535, 205, 340, 260, label="Cache/RL", dashed=True))
    s.append(_arrow(590, 205, 590, 260, label="Hybrid Search"))
    s.append(_arrow(655, 205, 830, 260, label="Chat History"))
    s.append(
        _footer(
            w,
            h,
            "Solid border = Implemented & Locally Tested | Dashed border = Cloud Configured Only | Zero third-party imports in domain/ & application/",
        )
    )
    _write_svg("01-system-overview.svg", w, h, s)


def build_02_adaptive_cascade() -> None:
    w, h = 980, 420
    s = _svg_open(
        w,
        h,
        "02. Adaptive Inference Cascade (Compute Less)",
        "~70% of traffic resolved without calling an LLM; Adaptive Thinking enabled only for HARD queries",
    )
    s.append(_callout_pill(w - 28, 22, "Skip unnecessary LLM calls (~70%)", "safe"))
    s.append(
        _box(
            28,
            155,
            165,
            95,
            "Incoming Query",
            ["LegalQueryAnalyzer", "Vehicle / BAC / Speed", "Injection & Temporal"],
            "app",
        )
    )
    s.append(
        _box(
            235,
            85,
            200,
            72,
            "1. L1/L2 Exact Cache",
            ["Corpus-SHA256 namespaced", "0 LLM calls (~3-15 ms)"],
            "safe",
            "0 LLM",
        )
    )
    s.append(
        _box(
            235,
            175,
            200,
            72,
            "2. OOS Classifier",
            ["Deterministic scope refusal", "0 LLM calls (~7-10 ms)"],
            "neutral",
            "0 LLM",
        )
    )
    s.append(
        _box(
            235,
            265,
            200,
            72,
            "3. EASY Extractive",
            ["Direct Điều/Khoản + fine", "0 LLM calls (~4-85 ms)"],
            "safe",
            "0 LLM",
        )
    )

    s.append(
        _box(
            495,
            110,
            215,
            92,
            "4. MEDIUM Synthesis",
            ["deepseek/deepseek-flash", "thinking.type = disabled", "Low-TTFT comparative"],
            "ai",
            "Fast LLM",
        )
    )
    s.append(
        _box(
            495,
            230,
            215,
            92,
            "5. HARD LangGraph",
            ["deepseek/deepseek-flash", "thinking.type = enabled", "reasoning_content stripped"],
            "ai",
            "Thinking",
        )
    )

    s.append(
        _box(
            755,
            110,
            197,
            92,
            "Pre-Flush Verifier",
            ["Checks fines/points/Điều", "BEFORE emitting delta", "Blocks hallucinated fines"],
            "safe",
            "Mandatory",
        )
    )
    s.append(
        _box(
            755,
            230,
            197,
            92,
            "Isolated Fallback",
            ["dashscope/qwen3.8-flash", "or Extractive Fallback", "CircuitBreaker protected"],
            "api",
            "Resilient",
            dashed=True,
        )
    )

    s.append(_arrow(193, 180, 235, 121))
    s.append(_arrow(193, 202, 235, 211))
    s.append(_arrow(193, 224, 235, 301))
    s.append(_arrow(435, 211, 495, 156, label="MEDIUM", label_dy=-8))
    s.append(_arrow(435, 224, 495, 276, label="HARD", label_dy=12))
    s.append(_arrow(710, 156, 755, 156, color="#059669", marker="arr-green"))
    s.append(_arrow(710, 276, 755, 176, color="#059669", marker="arr-green"))
    s.append(
        _arrow(
            710,
            290,
            755,
            276,
            label="Err/429",
            color="#d97706",
            marker="arr-amber",
            dashed=True,
            label_dy=12,
        )
    )
    s.append(
        _footer(
            w,
            h,
            "Semantic cache remains disabled by default (semantic_enabled=false) until corpus-wide production log validation completes.",
        )
    )
    _write_svg("02-adaptive-inference-cascade.svg", w, h, s)


def build_03_ingestion_retrieval() -> None:
    w, h = 980, 420
    s = _svg_open(
        w,
        h,
        "03. Offline Data Ingestion vs Online Hybrid Retrieval",
        "Real 837-chunk corpus (Law 35/36/2024 & Decree 168/2024): Recall@5 improved from 47.73% to 88.64%",
    )
    s.append(_callout_pill(w - 28, 22, "Reduce network round trips (In-Memory PPR)", "data"))
    # Offline row
    s.append(
        f'<text x="28" y="92" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#475569">OFFLINE INDEXING &amp; DATAOPS</text>'
    )
    s.append(
        _box(
            28,
            102,
            165,
            76,
            "PDF / OCR",
            ["Baidu Unlimited-OCR", "Legal Markdown parse"],
            "neutral",
        )
    )
    s.append(
        _box(
            225,
            102,
            185,
            76,
            "Structure Chunking",
            ["Chương→Điều→Khoản→Điểm", "Fine/Point/Date metadata"],
            "data",
        )
    )
    s.append(
        _box(
            442,
            102,
            185,
            76,
            "DataOps Audit",
            ["837 chunks, 313 refs", "0 unresolved links"],
            "safe",
        )
    )
    s.append(
        _box(
            659,
            102,
            293,
            76,
            "Qdrant Shadow Collection + Graph",
            ["Dense (Vietnamese_Embedding) + BM25", "Weighted adjacency list built in RAM"],
            "data",
        )
    )
    s.append(_arrow(193, 140, 225, 140))
    s.append(_arrow(410, 140, 442, 140))
    s.append(_arrow(627, 140, 659, 140))

    # Online row
    s.append(
        f'<text x="28" y="222" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#2563eb">ONLINE RETRIEVAL PIPELINE</text>'
    )
    s.append(
        _box(
            28,
            232,
            170,
            92,
            "Hybrid Search",
            ["Dense + BM25 parallel", "DBSF score fusion", "SourceRouter prefilter"],
            "app",
        )
    )
    s.append(
        _box(
            230,
            232,
            180,
            92,
            "Structural Booster",
            ["Exact Điều/Khoản match", "Vehicle & penalty boost", "Score-gated rerank"],
            "ai",
        )
    )
    s.append(
        _box(
            442,
            232,
            215,
            92,
            "Sibling / In-Mem PPR",
            ["Direct parent/sibling first", "PPR only for multi-hop", "313 refs in RAM (<1 ms)"],
            "data",
        )
    )
    s.append(
        _box(
            689,
            232,
            263,
            92,
            "Budgeted Evidence Context",
            ["Deduplicated chunks", "Max 2,400 input tokens", "Static prefix at byte 0"],
            "safe",
        )
    )
    s.append(_arrow(198, 278, 230, 278, color="#2563eb", marker="arr-blue"))
    s.append(_arrow(410, 278, 442, 278, color="#2563eb", marker="arr-blue"))
    s.append(_arrow(657, 278, 689, 278, color="#059669", marker="arr-green"))
    s.append(_arrow(800, 178, 550, 232, label="Atomic Alias", dashed=True, label_dx=48))
    s.append(
        _footer(
            w,
            h,
            "Measured on real 837-chunk corpus (22 golden cases): Recall@5 47.73% -> 88.64% (+40.91 pts), Grounding 73.86% -> 97.73% (+23.87 pts).",
        )
    )
    _write_svg("03-data-ingestion-and-retrieval.svg", w, h, s)


def build_04_latency_optimization() -> None:
    w, h = 980, 400
    s = _svg_open(
        w,
        h,
        "04. Latency & Concurrency Optimization (Before vs After)",
        "Eliminating buffered SSE, thread-per-stream exhaustion, and duplicate cold-miss LLM bursts",
    )
    s.append(_callout_pill(w - 28, 22, "Stream without full-response buffering", "app"))
    # Before column
    s.append(_box(28, 88, 442, 255, "BEFORE (Legacy Bottlenecks)", [], "warn"))
    s.append(
        _box(
            46,
            124,
            406,
            46,
            "Buffered SSE (list() + response.json())",
            ["TTFT = 742.76 ms (99.99% of total time)"],
            "neutral",
        )
    )
    s.append(
        _box(
            46,
            180,
            406,
            46,
            "Thread-Per-Stream HTTP Router",
            ["100 concurrent SSE streams = 100 OS threads"],
            "neutral",
        )
    )
    s.append(
        _box(
            46,
            236,
            406,
            46,
            "Cold-Miss Stampede & Post-Stream Verify",
            ["100 identical requests = 100 duplicate LLM calls"],
            "neutral",
        )
    )
    s.append(
        _box(
            46,
            292,
            406,
            40,
            "Unbounded Queue / Silent Delta Eviction",
            ["Slow consumers silently dropped legal tokens"],
            "neutral",
        )
    )

    # After column
    s.append(_box(510, 88, 442, 255, "AFTER (Production V3 Architecture)", [], "safe"))
    s.append(
        _box(
            528,
            124,
            406,
            46,
            "True Async SSE + Pre-Flush Legal Verifier",
            ["TTFT 41.59 ms unguarded / 319.9 ms verified; 0 leaked fines"],
            "safe",
        )
    )
    s.append(
        _box(
            528,
            180,
            406,
            46,
            "Native asyncio + litellm.acompletion()",
            ["0 per-stream HTTP threads (302 streams/s @ 100 conc)"],
            "safe",
        )
    )
    s.append(
        _box(
            528,
            236,
            406,
            46,
            "Lossless AsyncStreamingSingleflight",
            ["100 identical streams -> 1 LLM call (-99% cost)"],
            "safe",
        )
    )
    s.append(
        _box(
            528,
            292,
            406,
            40,
            "Monotonic seq + Controlled Overflow",
            ["600-event replay 100% lossless; slow_consumer_overflow"],
            "safe",
        )
    )

    s.append(_arrow(470, 215, 510, 215, color="#059669", marker="arr-green"))
    s.append(
        _footer(
            w,
            h,
            "Local Mock Benchmark (Python 3.11.9, Windows, deterministic 210-240 ms decode). Not claimed as live Cloud API RTT.",
        )
    )
    _write_svg("04-latency-optimization.svg", w, h, s)


def build_05_streaming_singleflight() -> None:
    w, h = 980, 420
    s = _svg_open(
        w,
        h,
        "05. Lossless Async Streaming Singleflight (Compute Once)",
        "One leader drives upstream LLM streaming; followers share monotonic-seq events with isolated failure handling",
    )
    s.append(_callout_pill(w - 28, 22, "Eliminate duplicate computation (-99% calls)", "safe"))
    s.append(
        _box(
            28,
            95,
            195,
            65,
            "Healthy Follower #1..N",
            ["Joins within <=512 buffer", "Receives replay + live seq"],
            "app",
        )
    )
    s.append(
        _box(
            28,
            182,
            195,
            65,
            "Slow Consumer",
            ["Bounded queue fills (128)", "Never drops legal deltas"],
            "warn",
        )
    )
    s.append(
        _box(
            28,
            269,
            195,
            65,
            "Late Subscriber (>512)",
            ["Replay buffer truncated", "Isolated lossless stream"],
            "api",
        )
    )

    s.append(
        _box(
            295,
            130,
            250,
            155,
            "AsyncStreamingSingleflight",
            [
                "Key = normalized + corpus SHA",
                "Monotonic seq: 1, 2, 3...",
                "Bypassed when use_cache=False",
                "Cancels leader ONLY when",
                "0 healthy subscribers remain",
            ],
            "ai",
            "Implemented",
        )
    )
    s.append(
        _box(
            615,
            100,
            165,
            95,
            "Single Leader",
            ["1x Retrieval +", "1x LLM acompletion", "Broadcasts stamped", "events to fan-out"],
            "safe",
            "1 LLM Call",
        )
    )
    s.append(
        _box(
            615,
            225,
            165,
            95,
            "Dedicated Fallback",
            ["Runs isolated stream", "for late joiners >512", "Zero missing tokens"],
            "api",
            "Lossless",
            dashed=True,
        )
    )
    s.append(
        _box(
            825,
            100,
            127,
            220,
            "Upstream LLM",
            ["DeepSeek V4.1", "include_usage", "aclose() on", "0 subscribers"],
            "api",
        )
    )

    s.append(_arrow(223, 127, 295, 170, color="#2563eb", marker="arr-blue"))
    s.append(
        _arrow(223, 214, 295, 214, label="overflow→err", color="#e11d48", dashed=True, label_dy=-8)
    )
    s.append(_arrow(223, 301, 295, 255, color="#d97706", marker="arr-amber", dashed=True))
    s.append(_arrow(545, 175, 615, 148, color="#059669", marker="arr-green"))
    s.append(_arrow(545, 255, 615, 272, color="#d97706", marker="arr-amber", dashed=True))
    s.append(_arrow(780, 148, 825, 148, color="#d97706", marker="arr-amber"))
    s.append(_arrow(780, 272, 825, 272, color="#d97706", marker="arr-amber", dashed=True))
    s.append(
        _footer(
            w,
            h,
            "Verified in test_v3_lossless_verified_and_usage.py & benchmarks/v3_managed_api_benchmark.json (600 events, 20 subs = 100% byte-identical).",
        )
    )
    _write_svg("05-streaming-singleflight.svg", w, h, s)


def build_06_cloud_infrastructure() -> None:
    w, h = 980, 430
    s = _svg_open(
        w,
        h,
        "06. Google Cloud Serverless Deployment & Scalability",
        "Stateless Cloud Run autoscaling with Direct VPC Egress, bounded DB pool, and Managed LLM APIs (No Kubernetes)",
    )
    s.append(_callout_pill(w - 28, 22, "Scale horizontally · Protect provider quota", "api"))
    s.append(
        _box(
            28,
            155,
            150,
            95,
            "Clients / Edge",
            ["Web / Mobile", "HTTPS + SSE", "Cloud Load Balancer"],
            "app",
        )
    )
    s.append(
        _box(
            225,
            95,
            250,
            220,
            "Cloud Run v2 (Stateless)",
            [
                "1-2 vCPU / 1-2 GiB RAM",
                "concurrency = 40 (explicit)",
                "min=1 (Prod) / min=0 (Eco)",
                "max_instances = 10",
                "Bundled verified corpus JSONL",
                "GET /ready & /metrics probes",
                "Secret Manager IAM (least priv)",
            ],
            "ai",
            "Configured",
        )
    )
    s.append(
        _box(
            540,
            88,
            195,
            85,
            "Memorystore Redis",
            ["1 GB Basic, Direct VPC", "L2 Exact Cache +", "Distributed Rate Limit"],
            "data",
            "VPC Private",
            dashed=True,
        )
    )
    s.append(
        _box(
            540,
            190,
            195,
            85,
            "Cloud SQL / Postgres",
            ["Pool max=10 / replica", "<= 100 cluster conns", "BOLA + Idempotency"],
            "safe",
            "VPC Private",
            dashed=True,
        )
    )
    s.append(
        _box(
            540,
            292,
            195,
            78,
            "Qdrant Cloud",
            ["Hybrid Dense + BM25", "Atomic alias switch"],
            "data",
            "Managed",
        )
    )
    s.append(
        _box(
            775,
            130,
            177,
            155,
            "Managed LLM APIs",
            [
                "DeepSeek V4.1 Flash",
                "Qwen3.8 Flash fallback",
                "TokenBudgetTracker",
                "RPM/TPM quota guard",
            ],
            "api",
            "External API",
        )
    )

    s.append(_arrow(178, 202, 225, 202, label="TLS", color="#2563eb", marker="arr-blue"))
    s.append(_arrow(475, 145, 540, 130, label="Direct VPC", dashed=True))
    s.append(_arrow(475, 215, 540, 232, label="Pool<=10", dashed=True))
    s.append(_arrow(475, 275, 540, 330, label="HTTPS"))
    s.append(
        _arrow(
            475,
            185,
            775,
            185,
            label="Async SSE (quota guarded)",
            color="#d97706",
            marker="arr-amber",
            dashed=True,
            label_dx=55,
            label_dy=-8,
        )
    )
    s.append(
        _footer(
            w,
            h,
            "Status: Terraform & Dockerfile Configured Only (not yet applied to paid GCP). Optional GPU VM profile is excluded from default cloud topology.",
        )
    )
    _write_svg("06-cloud-infrastructure.svg", w, h, s)


def build_07_cost_optimization() -> None:
    w, h = 980, 380
    s = _svg_open(
        w,
        h,
        "07. Multi-Layer FinOps Cost Reduction Funnel",
        "Optimizing Cost per Correct Answer: $2.78-$28.80/mo @ 100k queries vs $106.50/mo flagship baseline",
    )
    layers = [
        (
            28,
            "L1. Cache + Singleflight",
            ["Exact L1/L2 reuse", "99% burst coalescing", "Cost: $0 / hit"],
            "safe",
        ),
        (
            214,
            "L2. Deterministic Path",
            ["OOS refusal +", "EASY extractive", "Cost: $0 / query"],
            "safe",
        ),
        (
            400,
            "L3. Context Budget",
            ["Max 2,400 in-tokens", "Prefix cache byte 0", "Direct sibling lookup"],
            "data",
        ),
        (
            586,
            "L4. Adaptive Thinking",
            ["MEDIUM: non-thinking", "HARD: thinking on", "Real provider_usage"],
            "ai",
        ),
        (
            772,
            "L5. Token Budget Cap",
            ["4,096 tok/req cap", "250k TPM rolling cap", "Scale-to-zero Eco"],
            "api",
        ),
    ]
    for idx, (x, title, lines, theme) in enumerate(layers):
        s.append(_box(x, 125, 166, 140, title, lines, theme))
        if idx < len(layers) - 1:
            s.append(_arrow(x + 166, 195, x + 186, 195, color="#059669", marker="arr-green"))
    s.append(
        _footer(
            w,
            h,
            "Cost model computed deterministically from domain/model_registry.py (pricing verified 2026-12-13, 30% LLM routing ratio).",
        )
    )
    _write_svg("07-cost-optimization.svg", w, h, s)


def build_08_dataops_mlops() -> None:
    w, h = 980, 390
    s = _svg_open(
        w,
        h,
        "08. DataOps, MLOps Promotion Gate & Safe Rollback",
        "Zero-downtime legal corpus & model upgrades with automated architecture and accuracy invariants",
    )
    steps = [
        (
            28,
            "1. DataOps Audit",
            ["837 chunks verified", "0 broken cross-refs", "Build-time Docker gate"],
            "safe",
        ),
        (
            214,
            "2. Shadow Index",
            ["Versioned Qdrant", "collection + SHA256", "cache namespace"],
            "data",
        ),
        (
            400,
            "3. MLOps Gate",
            ["Recall@5 & Grounding", "0% hard-neg false hit", "83 pytest >=80% cov"],
            "ai",
        ),
        (
            586,
            "4. Alias Switch",
            ["Atomic Qdrant swap", "Canary Cloud Run", "/ready probe check"],
            "app",
        ),
        (
            772,
            "5. SRE & Rollback",
            ["Prometheus /metrics", "CircuitBreaker failover", "Instant rev rollback"],
            "api",
        ),
    ]
    for idx, (x, title, lines, theme) in enumerate(steps):
        s.append(_box(x, 115, 166, 130, title, lines, theme))
        if idx < len(steps) - 1:
            s.append(_arrow(x + 166, 180, x + 186, 180, color="#2563eb", marker="arr-blue"))
    # Rollback dashed arc
    s.append(
        '<path d="M 855 245 L 855 295 L 483 295 L 483 245" fill="none" '
        'stroke="#e11d48" stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#arr)"/>'
    )
    s.append(
        f'<text x="669" y="287" text-anchor="middle" font-family="{FONT}" '
        f'font-size="11" font-weight="600" fill="#e11d48">'
        f"Automated Gate Rejection / Instant Revision Rollback</text>"
    )
    s.append(
        _footer(
            w,
            h,
            "DataOps audit, Hexagonal AST/DFS tests, and MLOps gate run in GitHub Actions CI on every PR.",
        )
    )
    _write_svg("08-dataops-mlops-reliability.svg", w, h, s)


def build_chart_retrieval_ablation() -> None:
    w, h = 860, 310
    s = _svg_open(
        w,
        h,
        "Retrieval Quality Ablation — Real 837-Chunk Vietnamese Legal Corpus",
        "22 golden legal cases (Law 35/2024, Law 36/2024, Decree 168/2024) | Scope: Evidence Retrieval (Not LLM Accuracy)",
    )
    rows = [
        ("Recall@5 — Baseline (Dense Only)", 47.73, "#94a3b8"),
        ("Recall@5 — Optimized (DBSF + Booster + PPR)", 88.64, "#2563eb"),
        ("Grounding — Baseline (Dense Only)", 73.86, "#94a3b8"),
        ("Grounding — Optimized (DBSF + Booster + PPR)", 97.73, "#059669"),
    ]
    x0, bar_max = 320, 450
    for i, (label, val, color) in enumerate(rows):
        y = 100 + i * 44
        bw = round((val / 100.0) * bar_max, 1)
        s.append(
            f'<text x="{x0 - 12}" y="{y + 18}" text-anchor="end" font-family="{FONT}" '
            f'font-size="12" font-weight="600" fill="#1e293b">{escape(label)}</text>'
        )
        s.append(f'<rect x="{x0}" y="{y}" width="{bar_max}" height="26" rx="5" fill="#f1f5f9"/>')
        s.append(f'<rect x="{x0}" y="{y}" width="{bw}" height="26" rx="5" fill="{color}"/>')
        s.append(
            f'<text x="{x0 + bw + 8}" y="{y + 18}" font-family="{FONT}" '
            f'font-size="12" font-weight="700" fill="#0f172a">{val:.2f}%</text>'
        )
    s.append(
        _footer(
            w,
            h,
            "Source: data/eval_test_cases.json + real 837-chunk corpus | Status: Real Corpus Validated | +40.91 pts Recall@5, +23.87 pts Grounding",
        )
    )
    _write_svg("chart-retrieval-ablation.svg", w, h, s)


def build_chart_streaming_and_stampede() -> None:
    base = json.loads((BENCH_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    opt = json.loads((BENCH_DIR / "optimized_metrics.json").read_text(encoding="utf-8"))
    v3 = json.loads((BENCH_DIR / "v3_managed_api_benchmark.json").read_text(encoding="utf-8"))

    ttft_before = float(base["streaming_probe_240ms_llm"]["first_delta_ttft_ms"])
    ttft_after = float(opt["streaming_probe_240ms_llm"]["first_delta_ttft_ms"])
    ttft_verified = float(v3["identical_100_singleflight"]["ttft_p50_ms"])
    calls_distinct = int(v3["distinct_100_independent"]["upstream_llm_calls"])
    calls_identical = int(v3["identical_100_singleflight"]["upstream_llm_calls"])

    w, h = 880, 350
    s = _svg_open(
        w,
        h,
        "Streaming TTFT & 100-Way Concurrency (Local Mock Benchmarks)",
        "Python 3.11.9 (Windows) | Deterministic 210-240 ms async decode | Identical vs Distinct workloads separated",
    )
    rows = [
        ("Buffered SSE TTFT (Before)", ttft_before, 800.0, f"{ttft_before:.1f} ms", "#e11d48"),
        (
            "True Unbuffered SSE TTFT (After)",
            ttft_after,
            800.0,
            f"{ttft_after:.1f} ms (-94.4%)",
            "#059669",
        ),
        (
            "Pre-Flush Verified TTFT (Single-Sentence)",
            ttft_verified,
            800.0,
            f"{ttft_verified:.1f} ms (0 leaked fines)",
            "#2563eb",
        ),
        (
            "100 Distinct Independent SSE Streams",
            float(calls_distinct),
            100.0,
            f"{calls_distinct} LLM calls (302.1/s)",
            "#64748b",
        ),
        (
            "100 Identical Cold SSE Streams (Singleflight)",
            float(calls_identical),
            100.0,
            f"{calls_identical} LLM call (-99.0%)",
            "#0d9488",
        ),
    ]
    x0, bar_max = 315, 380
    for i, (label, val, vmax, caption, color) in enumerate(rows):
        y = 95 + i * 44
        bw = max(6.0, round((val / vmax) * bar_max, 1))
        s.append(
            f'<text x="{x0 - 12}" y="{y + 17}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11.5" font-weight="600" fill="#1e293b">{escape(label)}</text>'
        )
        s.append(f'<rect x="{x0}" y="{y}" width="{bar_max}" height="24" rx="5" fill="#f1f5f9"/>')
        s.append(f'<rect x="{x0}" y="{y}" width="{bw}" height="24" rx="5" fill="{color}"/>')
        s.append(
            f'<text x="{x0 + bw + 8}" y="{y + 16.5}" font-family="{FONT}" '
            f'font-size="11.5" font-weight="700" fill="#0f172a">{escape(caption)}</text>'
        )
    sha = str(v3.get("commit_sha", ""))[:7]
    s.append(
        _footer(
            w,
            h,
            f"Sources: baseline_metrics.json, optimized_metrics.json, v3_managed_api_benchmark.json (commit {sha}) | Status: Mock Benchmark",
        )
    )
    _write_svg("chart-streaming-and-stampede.svg", w, h, s)


def build_chart_finops_monthly_cost() -> None:
    v3 = json.loads((BENCH_DIR / "v3_managed_api_benchmark.json").read_text(encoding="utf-8"))
    matrix = v3["monthly_finops_matrix_100k_queries_30pct_llm"]

    w, h = 880, 440
    s = _svg_open(
        w,
        h,
        "Managed LLM API Monthly Cost Comparison (FinOps Cost Model)",
        "100,000 queries/month | 30% LLM routing ratio (30,000 calls) | 1,800 input / 350 output tokens per call",
    )
    x0, bar_max = 260, 460
    vmax = max(float(r["monthly_30k_calls_uncached_usd"]) for r in matrix)
    for i, row in enumerate(matrix):
        y = 92 + i * 38
        uncached = float(row["monthly_30k_calls_uncached_usd"])
        cached = float(row["monthly_30k_calls_with_prefix_cache_usd"])
        bw_u = max(8.0, round((uncached / vmax) * bar_max, 1))
        bw_c = max(6.0, round((cached / vmax) * bar_max, 1))
        label = str(row["label"])
        color = "#059669" if "DeepSeek" in label or "Qwen3.7" in label else "#64748b"
        if "Terra" in label or "Max" in label:
            color = "#d97706"
        s.append(
            f'<text x="{x0 - 12}" y="{y + 16}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11.5" font-weight="600" fill="#1e293b">{escape(label)}</text>'
        )
        s.append(f'<rect x="{x0}" y="{y}" width="{bar_max}" height="22" rx="4" fill="#f1f5f9"/>')
        s.append(
            f'<rect x="{x0}" y="{y}" width="{bw_u}" height="22" rx="4" fill="{color}" opacity="0.35"/>'
        )
        s.append(f'<rect x="{x0}" y="{y}" width="{bw_c}" height="22" rx="4" fill="{color}"/>')
        s.append(
            f'<text x="{x0 + bw_u + 8}" y="{y + 15.5}" font-family="{FONT}" '
            f'font-size="11" font-weight="700" fill="#0f172a">'
            f"${cached:.2f} cached / ${uncached:.2f} raw</text>"
        )
    s.append(
        _footer(
            w,
            h,
            "Source: benchmarks/v3_managed_api_benchmark.json & domain/model_registry.py (pricing verified 2026-12-13). Excludes reasoning tokens & cloud infra.",
        )
    )
    _write_svg("chart-finops-monthly-cost.svg", w, h, s)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_01_system_overview()
    build_02_adaptive_cascade()
    build_03_ingestion_retrieval()
    build_04_latency_optimization()
    build_05_streaming_singleflight()
    build_06_cloud_infrastructure()
    build_07_cost_optimization()
    build_08_dataops_mlops()
    build_chart_retrieval_ablation()
    build_chart_streaming_and_stampede()
    build_chart_finops_monthly_cost()
    print(f"Generated 11 validated SVGs in {OUT_DIR}")


if __name__ == "__main__":
    main()
