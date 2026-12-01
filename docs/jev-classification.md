# Jev Query Classification & Conformal Escalation

Set `TYPESAFE_API_KEY` to a TypeSafe API key in the backend environment to enable TypeSafe's non-autoregressive System One `Jev` decision model:

- `JEV_MODEL` (default `jev-latest`)
- `JEV_TIMEOUT_SECONDS` (default `3.0`)
- `JEV_MIN_CONFIDENCE` (default `0.7`, range `0–1`; calibrate against labeled Vietnamese questions)
- `JEV_ESCALATION_ONLY` (default `false`; set `true` to run sub-millisecond local Conformal Classification first and invoke `Jev` over WAN **only** when the conformal prediction set $|C(x)| > 1$ is uncertain)

## Tiered Execution Mapping

`Jev` returns `easy`, `medium`, `hard`, or `out_of_scope`:

1. **`out_of_scope`:** Returns the externalized refusal template immediately (`0` Qdrant calls, `0` LLM calls).
2. **`easy` (`SIMPLE_LEGAL`):** Executes the direct `DBSF + StructuralBooster + PersonalizedPageRank` extractive statutory path (`0` LLM calls).
3. **`medium` (`COMPLEX_LEGAL` + `difficulty="medium"`):** Executes **Single-Pass Medium RAG** — parallel dual-vehicle/provision retrieval followed by **1 single-pass grounded LLM synthesis call** (bypassing multi-step LangGraph decomposition, grading, and rewriting).
4. **`hard` (`COMPLEX_LEGAL` + `difficulty="hard"`):** Executes `LangGraphAgentAdapter` with deterministic Vietnamese multi-violation clause splitting (`split_compound_query`) and zero-LLM calibrated score grading (`score_grader_threshold = 0.35`).

On any timeout, network error, invalid schema, or confidence below `JEV_MIN_CONFIDENCE`, `AnswerQueryUseCase` automatically falls back to the boundary-safe `QueryClassifier` + `SplitConformalCalibrator`. Increment `CACHE_VERSION` when changing routing policies so cached answers are re-evaluated cleanly.

API contract: https://docs.typesafe.ai/introduction/quickstart
