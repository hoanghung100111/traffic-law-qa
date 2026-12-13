"""Pure domain per-model endpoint registry isolating managed APIs from self-hosted GPU routes."""

from dataclasses import dataclass

RETIRED_MODEL_IDS: frozenset[str] = frozenset(
    {
        "gemini/gemini-2.0-flash-lite",
        "gemini/gemini-2.0-flash-lite-001",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash-lite-001",
    }
)

_MANAGED_PREFIXES: tuple[str, ...] = ("gemini/", "anthropic/", "vertex_ai/", "bedrock/")


@dataclass(frozen=True)
class ModelEndpointSpec:
    """Per-model execution, endpoint, timeout, token-limit, and FinOps pricing specification."""

    model_id: str
    provider: str = "litellm"
    api_base: str | None = None
    timeout_seconds: float = 30.0
    max_output_tokens: int = 1024
    context_window_tokens: int = 32768
    input_cost_per_1m_usd: float = 0.10
    output_cost_per_1m_usd: float = 0.40
    rpm_limit: int = 60
    tpm_limit: int = 250_000

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate request USD cost from input and output token counts."""
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m_usd
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 8)


def is_managed_cloud_model(model_id: str) -> bool:
    """Return True when model_id targets a managed cloud provider endpoint."""
    normalized = model_id.strip().lower()
    return normalized.startswith(_MANAGED_PREFIXES)


def is_retired_model(model_id: str) -> bool:
    """Return True when model_id is known to be shut down by its upstream provider."""
    return model_id.strip().lower() in RETIRED_MODEL_IDS


def resolve_endpoint_spec(
    model_id: str,
    *,
    api_base: str | None = None,
    timeout_seconds: float = 30.0,
    max_output_tokens: int = 1024,
) -> ModelEndpointSpec:
    """Bind api_base strictly to self-hosted routes; managed cloud models never inherit GPU base."""
    cleaned_id = model_id.strip()
    cleaned_base = (api_base or "").strip() or None
    effective_base = None if is_managed_cloud_model(cleaned_id) else cleaned_base
    provider = cleaned_id.split("/", 1)[0] if "/" in cleaned_id else "litellm"
    lowered = cleaned_id.lower()
    if "3.1-flash-lite" in lowered or "2.5-flash-lite" in lowered:
        in_price, out_price, ctx = 0.10, 0.40, 1_048_576
    elif "2.5-flash" in lowered:
        in_price, out_price, ctx = 0.30, 2.50, 1_048_576
    elif effective_base is not None:
        in_price, out_price, ctx = 0.0, 0.0, 8192
    else:
        in_price, out_price, ctx = 0.15, 0.60, 128_000
    return ModelEndpointSpec(
        model_id=cleaned_id,
        provider=provider,
        api_base=effective_base,
        timeout_seconds=timeout_seconds,
        max_output_tokens=max_output_tokens,
        context_window_tokens=ctx,
        input_cost_per_1m_usd=in_price,
        output_cost_per_1m_usd=out_price,
    )
