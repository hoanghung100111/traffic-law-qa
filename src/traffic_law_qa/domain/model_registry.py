"""Pure domain per-model endpoint, pricing, and usage registry for managed APIs & optional GPU."""

from dataclasses import dataclass
from typing import Literal

UsageSource = Literal["provider_usage", "estimated", "unavailable"]

RETIRED_MODEL_IDS: frozenset[str] = frozenset(
    {
        "gemini/gemini-2.0-flash-lite",
        "gemini/gemini-2.0-flash-lite-001",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash-lite-001",
    }
)

_MANAGED_PREFIXES: tuple[str, ...] = (
    "deepseek/",
    "dashscope/",
    "gemini/",
    "anthropic/",
    "vertex_ai/",
    "bedrock/",
    "openai/gpt-",
    "openai/o1",
    "openai/o3",
    "openai/o4",
)


@dataclass(frozen=True)
class TokenUsage:
    """Real or explicitly tagged token accounting (never conflates SSE deltas with tokens)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    source: UsageSource = "unavailable"

    @property
    def total_tokens(self) -> int:
        return (
            max(0, self.prompt_tokens)
            + max(0, self.completion_tokens)
            + max(0, self.reasoning_tokens)
        )


@dataclass(frozen=True)
class ModelEndpointSpec:
    """Per-model execution, endpoint, thinking capability, and versioned FinOps pricing spec."""

    model_id: str
    provider: str = "litellm"
    api_base: str | None = None
    credential_env: str = "LLM_API_KEY"
    timeout_seconds: float = 30.0
    max_output_tokens: int = 1024
    context_window_tokens: int = 32768
    supports_thinking: bool = False
    supports_streaming: bool = True
    supports_structured_output: bool = True
    supports_stream_usage: bool = True
    input_cost_per_1m_usd: float = 0.15
    cached_input_cost_per_1m_usd: float = 0.03
    output_cost_per_1m_usd: float = 0.60
    off_peak_discount_ratio: float = 1.0
    rpm_limit: int = 60
    tpm_limit: int = 250_000
    lifecycle_status: str = "active"
    pricing_verified_date: str = "2026-12-13"

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        cached_input_tokens: int = 0,
        reasoning_tokens: int = 0,
        off_peak: bool = False,
    ) -> float:
        """Compute USD cost including cached input discount, reasoning tokens, and off-peak rate."""
        total_in = max(0, input_tokens)
        cached_in = min(total_in, max(0, cached_input_tokens))
        uncached_in = total_in - cached_in
        total_out = max(0, output_tokens) + max(0, reasoning_tokens)
        mult = self.off_peak_discount_ratio if off_peak else 1.0
        in_cost = (uncached_in / 1_000_000.0) * self.input_cost_per_1m_usd * mult
        cache_cost = (cached_in / 1_000_000.0) * self.cached_input_cost_per_1m_usd * mult
        out_cost = (total_out / 1_000_000.0) * self.output_cost_per_1m_usd * mult
        return round(in_cost + cache_cost + out_cost, 8)

    def compute_usage_cost_usd(
        self,
        usage: TokenUsage,
        *,
        off_peak: bool = False,
    ) -> float | None:
        """Return USD cost for verified/estimated usage, or None when usage is unavailable."""
        if usage.source == "unavailable":
            return None
        return self.estimate_cost_usd(
            usage.prompt_tokens,
            usage.completion_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            off_peak=off_peak,
        )


def is_managed_cloud_model(model_id: str) -> bool:
    """Return True when model_id targets a managed cloud provider API endpoint."""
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
    """Resolve per-model spec with strict endpoint isolation between managed APIs and GPU."""
    cleaned_id = model_id.strip()
    cleaned_base = (api_base or "").strip() or None
    effective_base = None if is_managed_cloud_model(cleaned_id) else cleaned_base
    provider = cleaned_id.split("/", 1)[0] if "/" in cleaned_id else "litellm"
    lowered = cleaned_id.lower()
    lifecycle = "retired" if is_retired_model(cleaned_id) else "active"

    if "deepseek-flash" in lowered or "deepseek-v4" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="deepseek",
            api_base=None,
            credential_env="DEEPSEEK_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=128_000,
            supports_thinking=True,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.30,
            cached_input_cost_per_1m_usd=0.075,
            output_cost_per_1m_usd=1.20,
            off_peak_discount_ratio=0.50,
            rpm_limit=120,
            tpm_limit=500_000,
            lifecycle_status=lifecycle,
        )
    if "qwen3.7-flash" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="dashscope",
            api_base=None,
            credential_env="DASHSCOPE_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=32_768,
            supports_thinking=True,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.03,
            cached_input_cost_per_1m_usd=0.015,
            output_cost_per_1m_usd=0.13,
            rpm_limit=120,
            tpm_limit=500_000,
            lifecycle_status=lifecycle,
        )
    if "qwen3.8-flash" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="dashscope",
            api_base=None,
            credential_env="DASHSCOPE_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=128_000,
            supports_thinking=True,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.15,
            cached_input_cost_per_1m_usd=0.0375,
            output_cost_per_1m_usd=0.47,
            rpm_limit=120,
            tpm_limit=500_000,
            lifecycle_status=lifecycle,
        )
    if "qwen4-max" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="dashscope",
            api_base=None,
            credential_env="DASHSCOPE_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=128_000,
            supports_thinking=True,
            supports_stream_usage=True,
            input_cost_per_1m_usd=1.20,
            cached_input_cost_per_1m_usd=0.30,
            output_cost_per_1m_usd=4.80,
            rpm_limit=60,
            tpm_limit=250_000,
            lifecycle_status=lifecycle,
        )
    if "gpt-6-luna" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="openai",
            api_base=None,
            credential_env="OPENAI_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=128_000,
            supports_thinking=False,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.10,
            cached_input_cost_per_1m_usd=0.025,
            output_cost_per_1m_usd=0.50,
            rpm_limit=120,
            tpm_limit=500_000,
            lifecycle_status=lifecycle,
        )
    if "gpt-6.1-terra" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="openai",
            api_base=None,
            credential_env="OPENAI_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=256_000,
            supports_thinking=True,
            supports_stream_usage=True,
            input_cost_per_1m_usd=1.00,
            cached_input_cost_per_1m_usd=0.25,
            output_cost_per_1m_usd=5.00,
            rpm_limit=60,
            tpm_limit=250_000,
            lifecycle_status=lifecycle,
        )
    if "3.1-flash-lite" in lowered or "2.5-flash-lite" in lowered:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider="gemini",
            api_base=None,
            credential_env="GEMINI_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=1_048_576,
            supports_thinking=False,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.10,
            cached_input_cost_per_1m_usd=0.025,
            output_cost_per_1m_usd=0.40,
            lifecycle_status=lifecycle,
        )
    if effective_base is not None:
        return ModelEndpointSpec(
            model_id=cleaned_id,
            provider=provider,
            api_base=effective_base,
            credential_env="OPENAI_API_KEY",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            context_window_tokens=8192,
            supports_thinking=False,
            supports_stream_usage=True,
            input_cost_per_1m_usd=0.0,
            cached_input_cost_per_1m_usd=0.0,
            output_cost_per_1m_usd=0.0,
            lifecycle_status=lifecycle,
        )
    return ModelEndpointSpec(
        model_id=cleaned_id,
        provider=provider,
        api_base=effective_base,
        timeout_seconds=timeout_seconds,
        max_output_tokens=max_output_tokens,
        context_window_tokens=128_000,
        input_cost_per_1m_usd=0.15,
        cached_input_cost_per_1m_usd=0.0375,
        output_cost_per_1m_usd=0.60,
        lifecycle_status=lifecycle,
    )
