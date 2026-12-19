"""LiteLLM generation adapter with endpoint isolation, adaptive thinking, & real usage."""

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Literal

from traffic_law_qa.domain.circuit_breaker import CircuitBreaker
from traffic_law_qa.domain.exceptions import ConfigurationError, DependencyUnavailableError
from traffic_law_qa.domain.model_registry import (
    ModelEndpointSpec,
    TokenUsage,
    is_retired_model,
    resolve_endpoint_spec,
)

logger = logging.getLogger(__name__)
ThinkingMode = Literal["disabled", "enabled"]


def _extract_usage(obj: Any) -> TokenUsage | None:
    """Extract real provider token usage (prompt, completion, reasoning, cached) if present."""
    usage = getattr(obj, "usage", None)
    if usage is None and isinstance(obj, dict):
        usage = obj.get("usage")
    if usage is None:
        return None

    def _get_int(source: Any, *keys: str) -> int:
        for key in keys:
            val = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
            if isinstance(val, int) and val >= 0:
                return val
        return 0

    prompt_tokens = _get_int(usage, "prompt_tokens", "input_tokens")
    completion_tokens = _get_int(usage, "completion_tokens", "output_tokens")

    comp_details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )
    reasoning_tokens = _get_int(usage, "reasoning_tokens")
    if reasoning_tokens == 0 and comp_details is not None:
        reasoning_tokens = _get_int(comp_details, "reasoning_tokens")

    prompt_details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    cached_tokens = _get_int(usage, "prompt_cache_hit_tokens", "cached_tokens")
    if cached_tokens == 0 and prompt_details is not None:
        cached_tokens = _get_int(prompt_details, "cached_tokens")

    if prompt_tokens == 0 and completion_tokens == 0 and reasoning_tokens == 0:
        return None
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_input_tokens=cached_tokens,
        source="provider_usage",
    )


def _extract_delta_content(chunk: Any) -> str:
    """Return user-visible delta content only; strictly strips internal reasoning_content."""
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) and content else ""


class LiteLLMGenerationAdapter:
    """Executes sync/async completions with adaptive thinking and real provider usage."""

    def __init__(
        self,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
        temperature: float,
        num_retries: int,
        completion_fn: Callable[..., Any],
        fallback_model: str | None = None,
        api_base: str | None = None,
        fallback_api_base: str | None = None,
        acompletion_fn: Callable[..., Any] | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        thinking_mode: ThinkingMode = "disabled",
    ) -> None:
        if not model.strip():
            raise ConfigurationError("LiteLLM model identifier cannot be empty")
        if timeout_seconds <= 0.0 or max_output_tokens < 1 or num_retries < 0:
            raise ConfigurationError("Invalid LiteLLM generation limits")
        self._primary: ModelEndpointSpec = resolve_endpoint_spec(
            model,
            api_base=api_base,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )
        self._fallback: ModelEndpointSpec | None = (
            resolve_endpoint_spec(
                fallback_model,
                api_base=fallback_api_base,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
            )
            if fallback_model and fallback_model.strip()
            else None
        )
        if is_retired_model(self._primary.model_id):
            logger.warning(
                "Configured primary model %s is retired; migrate to deepseek/deepseek-flash",
                self._primary.model_id,
            )
        self._temperature = temperature
        self._retries = num_retries
        self._completion_fn = completion_fn
        self._acompletion_fn = acompletion_fn
        self._breaker = circuit_breaker or CircuitBreaker()
        self._thinking_mode: ThinkingMode = thinking_mode
        self._last_usage: TokenUsage = TokenUsage(source="unavailable")

    @property
    def primary_spec(self) -> ModelEndpointSpec:
        """Return resolved primary model endpoint specification."""
        return self._primary

    @property
    def fallback_spec(self) -> ModelEndpointSpec | None:
        """Return resolved fallback model endpoint specification (never inherits GPU api_base)."""
        return self._fallback

    def consume_last_usage(self) -> TokenUsage:
        """Return and reset the real provider TokenUsage captured by the most recent call."""
        usage = self._last_usage
        self._last_usage = TokenUsage(source="unavailable")
        return usage

    @staticmethod
    def _split_role_messages(prompt: str) -> list[dict[str, str]]:
        """Separate static system rules from untrusted evidence/question roles."""
        marker = "\n\nVăn bản pháp luật được xác thực:\n"
        if marker in prompt:
            sys_part, user_part = prompt.split(marker, 1)
            if sys_part.strip() and user_part.strip():
                return [
                    {"role": "system", "content": sys_part.strip()},
                    {"role": "user", "content": f"Văn bản pháp luật được xác thực:\n{user_part}"},
                ]
        return [{"role": "user", "content": prompt}]

    def _build_kwargs(
        self, spec: ModelEndpointSpec, prompt: str, *, stream: bool = False
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": spec.model_id,
            "messages": self._split_role_messages(prompt),
            "timeout": spec.timeout_seconds,
            "max_tokens": spec.max_output_tokens,
            "num_retries": self._retries,
        }
        thinking_active = spec.supports_thinking and self._thinking_mode == "enabled"
        # DeepSeek thinking mode disallows temperature tuning; only pass temperature when safe.
        if not (spec.provider == "deepseek" and thinking_active):
            kwargs["temperature"] = self._temperature
        if spec.provider == "deepseek" and spec.supports_thinking:
            kwargs["extra_body"] = {
                "thinking": {"type": "enabled" if thinking_active else "disabled"}
            }
        elif spec.provider == "dashscope" and spec.supports_thinking:
            kwargs["extra_body"] = {"enable_thinking": thinking_active}

        if spec.api_base is not None:
            kwargs["api_base"] = spec.api_base
        if stream:
            kwargs["stream"] = True
            if spec.supports_stream_usage:
                kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def generate(self, prompt: str) -> str:
        """Invoke provider completion with circuit breaker and endpoint-isolated fallback."""
        self._last_usage = TokenUsage(source="unavailable")
        if not self._breaker.allow_request():
            if self._fallback and self._fallback.model_id != self._primary.model_id:
                return self._call_single(self._fallback, prompt)
            raise DependencyUnavailableError("LiteLLM circuit breaker is open")
        try:
            text = self._call_single(self._primary, prompt)
            self._breaker.record_success()
            return text
        except DependencyUnavailableError:
            self._breaker.record_failure()
            if self._fallback and self._fallback.model_id != self._primary.model_id:
                return self._call_single(self._fallback, prompt)
            raise

    def _call_single(self, spec: ModelEndpointSpec, prompt: str) -> str:
        try:
            response = self._completion_fn(**self._build_kwargs(spec, prompt, stream=False))
            usage = _extract_usage(response)
            if usage is not None:
                self._last_usage = usage
            text = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM completion request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise DependencyUnavailableError("LiteLLM returned an empty completion")
        return text.strip()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Stream synchronous completion token deltas closing upstream socket on cancellation."""
        self._last_usage = TokenUsage(source="unavailable")
        if not self._breaker.allow_request():
            if self._fallback and self._fallback.model_id != self._primary.model_id:
                stream = self._open_stream(self._fallback, prompt)
            else:
                raise DependencyUnavailableError("LiteLLM circuit breaker is open")
        else:
            stream = self._open_stream(self._primary, prompt)
        try:
            for chunk in stream:
                usage = _extract_usage(chunk)
                if usage is not None:
                    self._last_usage = usage
                delta = _extract_delta_content(chunk)
                if delta:
                    yield delta
            self._breaker.record_success()
        except GeneratorExit:
            raise
        except Exception as exc:  # noqa: BLE001
            self._breaker.record_failure()
            raise DependencyUnavailableError("LiteLLM streaming request failed") from exc
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

    async def generate_stream_async(self, prompt: str) -> AsyncIterator[str]:
        """Native async token streaming via litellm.acompletion(stream=True)."""
        self._last_usage = TokenUsage(source="unavailable")
        if self._acompletion_fn is None:
            for delta in self.generate_stream(prompt):
                yield delta
            return

        if not self._breaker.allow_request():
            if self._fallback and self._fallback.model_id != self._primary.model_id:
                stream = await self._open_stream_async(self._fallback, prompt)
            else:
                raise DependencyUnavailableError("LiteLLM circuit breaker is open")
        else:
            stream = await self._open_stream_async(self._primary, prompt)

        try:
            async for chunk in stream:
                usage = _extract_usage(chunk)
                if usage is not None:
                    self._last_usage = usage
                delta = _extract_delta_content(chunk)
                if delta:
                    yield delta
            self._breaker.record_success()
        except Exception as exc:  # noqa: BLE001
            self._breaker.record_failure()
            raise DependencyUnavailableError("LiteLLM async streaming request failed") from exc
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()

    def _open_stream(self, spec: ModelEndpointSpec, prompt: str) -> Any:
        try:
            return self._completion_fn(**self._build_kwargs(spec, prompt, stream=True))
        except Exception as exc:  # noqa: BLE001
            self._breaker.record_failure()
            if self._fallback and spec.model_id != self._fallback.model_id:
                return self._open_stream(self._fallback, prompt)
            raise DependencyUnavailableError("LiteLLM streaming open failed") from exc

    async def _open_stream_async(self, spec: ModelEndpointSpec, prompt: str) -> Any:
        assert self._acompletion_fn is not None
        try:
            return await self._acompletion_fn(**self._build_kwargs(spec, prompt, stream=True))
        except Exception as exc:  # noqa: BLE001
            self._breaker.record_failure()
            if self._fallback and spec.model_id != self._fallback.model_id:
                return await self._open_stream_async(self._fallback, prompt)
            raise DependencyUnavailableError("LiteLLM async streaming open failed") from exc
