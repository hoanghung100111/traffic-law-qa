"""LiteLLM text generation adapter supporting bounded completions plus SSE streams."""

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
    ) -> None:
        if not model.strip():
            raise ConfigurationError("LiteLLM model identifier cannot be empty")
        if timeout_seconds <= 0.0 or max_output_tokens < 1 or num_retries < 0:
            raise ConfigurationError("Invalid LiteLLM generation limits")
        self._model = model.strip()
        self._timeout = timeout_seconds
        self._max_tokens = max_output_tokens
        self._temperature = temperature
        self._retries = num_retries
        self._completion_fn = completion_fn

    def generate(self, prompt: str) -> str:
        """Invoke provider completion returning stripped non-empty text."""
        try:
            response = self._completion_fn(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                timeout=self._timeout,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                num_retries=self._retries,
            )
            text = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM completion request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise DependencyUnavailableError("LiteLLM returned an empty completion")
        return text.strip()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        """Stream completion token deltas lowering Time-To-First-Token."""
        try:
            stream = self._completion_fn(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                timeout=self._timeout,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                num_retries=self._retries,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if isinstance(delta, str) and delta:
                    yield delta
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM streaming request failed") from exc
