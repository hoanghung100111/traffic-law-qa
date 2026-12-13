"""LiteLLM text generation adapter supporting fallback models plus clean SSE streams."""

from collections.abc import Callable, Iterator
from typing import Any

from traffic_law_qa.domain.exceptions import ConfigurationError, DependencyUnavailableError


class LiteLLMGenerationAdapter:
    """Executes LLM completions or token streams via LiteLLM across cloud or vLLM."""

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
    ) -> None:
        if not model.strip():
            raise ConfigurationError("LiteLLM model identifier cannot be empty")
        if timeout_seconds <= 0.0 or max_output_tokens < 1 or num_retries < 0:
            raise ConfigurationError("Invalid LiteLLM generation limits")
        self._model = model.strip()
        self._fallback = (fallback_model or "").strip() or None
        self._api_base = (api_base or "").strip() or None
        self._timeout = timeout_seconds
        self._max_tokens = max_output_tokens
        self._temperature = temperature
        self._retries = num_retries
        self._completion_fn = completion_fn

    def generate(self, prompt: str) -> str:
        """Invoke provider completion with optional fallback returning stripped text."""
        try:
            return self._call_single(self._model, prompt)
        except DependencyUnavailableError:
            if self._fallback and self._fallback != self._model:
                return self._call_single(self._fallback, prompt)
            raise

    def _call_single(self, target_model: str, prompt: str) -> str:
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "user", "content": prompt}],
            "timeout": self._timeout,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "num_retries": self._retries,
        }
        if self._api_base is not None:
            kwargs["api_base"] = self._api_base
        try:
            response = self._completion_fn(**kwargs)
            text = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM completion request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise DependencyUnavailableError("LiteLLM returned an empty completion")
        return text.strip()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Stream completion token deltas closing upstream socket on cancellation."""
        stream = self._open_stream(self._model, prompt)
        try:
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if isinstance(delta, str) and delta:
                    yield delta
        except GeneratorExit:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM streaming request failed") from exc
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()

    def _open_stream(self, target_model: str, prompt: str) -> Any:
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "user", "content": prompt}],
            "timeout": self._timeout,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "num_retries": self._retries,
            "stream": True,
        }
        if self._api_base is not None:
            kwargs["api_base"] = self._api_base
        try:
            return self._completion_fn(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if self._fallback and target_model != self._fallback:
                return self._open_stream(self._fallback, prompt)
            raise DependencyUnavailableError("LiteLLM streaming open failed") from exc
