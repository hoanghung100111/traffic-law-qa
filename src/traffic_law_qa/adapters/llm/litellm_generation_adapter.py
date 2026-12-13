"""LiteLLM generation adapter with endpoint isolation, circuit breaker, and async SSE."""

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from traffic_law_qa.domain.circuit_breaker import CircuitBreaker
from traffic_law_qa.domain.exceptions import ConfigurationError, DependencyUnavailableError
from traffic_law_qa.domain.model_registry import (
    ModelEndpointSpec,
    is_retired_model,
    resolve_endpoint_spec,
)

logger = logging.getLogger(__name__)


class LiteLLMGenerationAdapter:
    """Executes sync completions, sync streams, or native async streams across cloud or vLLM."""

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
                "Configured primary model %s is retired; migrate to gemini/gemini-2.5-flash-lite",
                self._primary.model_id,
            )
        self._temperature = temperature
        self._retries = num_retries
        self._completion_fn = completion_fn
        self._acompletion_fn = acompletion_fn
        self._breaker = circuit_breaker or CircuitBreaker()

    @property
    def primary_spec(self) -> ModelEndpointSpec:
        """Return resolved primary model endpoint specification."""
        return self._primary

    @property
    def fallback_spec(self) -> ModelEndpointSpec | None:
        """Return resolved fallback model endpoint specification (never inherits GPU api_base)."""
        return self._fallback

    def _build_kwargs(
        self, spec: ModelEndpointSpec, prompt: str, *, stream: bool = False
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": spec.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "timeout": spec.timeout_seconds,
            "max_tokens": spec.max_output_tokens,
            "temperature": self._temperature,
            "num_retries": self._retries,
        }
        if spec.api_base is not None:
            kwargs["api_base"] = spec.api_base
        if stream:
            kwargs["stream"] = True
        return kwargs

    def generate(self, prompt: str) -> str:
        """Invoke provider completion with circuit breaker and endpoint-isolated fallback."""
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
            text = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM completion request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise DependencyUnavailableError("LiteLLM returned an empty completion")
        return text.strip()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Stream synchronous completion token deltas closing upstream socket on cancellation."""
        if not self._breaker.allow_request():
            if self._fallback and self._fallback.model_id != self._primary.model_id:
                stream = self._open_stream(self._fallback, prompt)
            else:
                raise DependencyUnavailableError("LiteLLM circuit breaker is open")
        else:
            stream = self._open_stream(self._primary, prompt)
        try:
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if isinstance(delta, str) and delta:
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
                delta = chunk.choices[0].delta.content
                if isinstance(delta, str) and delta:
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
