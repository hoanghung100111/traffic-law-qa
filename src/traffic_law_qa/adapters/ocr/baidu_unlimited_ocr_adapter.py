"""Baidu Unlimited-OCR adapter calling Qianfan Cloud or local vLLM endpoints."""

from collections.abc import Sequence
from typing import Any

import httpx

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.ports.ocr_port import DocumentPage


class BaiduUnlimitedOcrAdapter:
    """Transcribes multi-page legal documents via Baidu Unlimited-OCR chat completions."""

    def __init__(
        self,
        client: httpx.Client,
        endpoint_url: str,
        model: str,
        prompt: str,
        api_key: str | None = None,
        timeout_seconds: float = 90.0,
        max_output_tokens: int = 8192,
        temperature: float = 0.0,
        max_pages_per_batch: int = 8,
    ) -> None:
        self._client = client
        self._endpoint = endpoint_url
        self._model = model
        self._prompt = prompt
        self._api_key = (api_key or "").strip()
        self._timeout = timeout_seconds
        self._max_tokens = max_output_tokens
        self._temperature = temperature
        self._batch_size = max_pages_per_batch

    def extract_markdown(self, pages: Sequence[DocumentPage]) -> str:
        """Send batched base64 page images returning concatenated legal Markdown."""
        if not pages:
            raise ValidationError("Document contains zero pages for OCR")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        segments: list[str] = []
        for offset in range(0, len(pages), self._batch_size):
            batch = pages[offset : offset + self._batch_size]
            content_blocks: list[dict[str, Any]] = [{"type": "text", "text": self._prompt}]
            for page in batch:
                data_url = f"data:{page.mime_type};base64,{page.data_base64}"
                content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})

            payload: dict[str, Any] = {
                "model": self._model,
                "messages": [{"role": "user", "content": content_blocks}],
                "max_tokens": self._max_tokens,
                "temperature": self._temperature,
                "stream": False,
            }
            try:
                response = self._client.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                )
                response.raise_for_status()
                body = response.json()
                text = body["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                raise DependencyUnavailableError("Baidu Unlimited-OCR request failed") from exc

            if not isinstance(text, str) or not text.strip():
                raise DependencyUnavailableError("Baidu Unlimited-OCR returned empty transcription")
            segments.append(text.strip())

        return "\n\n".join(segments)
