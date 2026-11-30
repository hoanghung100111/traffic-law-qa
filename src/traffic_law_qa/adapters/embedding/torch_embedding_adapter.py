"""PyTorch HuggingFace dense embedding adapter using attention-masked mean pooling."""

from collections.abc import Sequence
from typing import Any

import torch

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class TorchEmbeddingAdapter:
    """Encodes Vietnamese legal texts using a local or container-cached Transformer."""

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        device: str,
        max_length: int = 512,
        max_texts: int = 64,
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self._max_length = max_length
        self._max_texts = max_texts
        self._dimension = int(model.config.hidden_size)

    @property
    def dimension(self) -> int:
        """Return hidden vector dimension of the loaded Transformer."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Encode a bounded list of texts into L2-normalized dense vectors."""
        if not texts:
            raise ValidationError("Texts cannot be empty")
        if len(texts) > self._max_texts:
            raise ValidationError(f"Maximum {self._max_texts} texts allowed per encode call")
        try:
            encoded = self._tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                output = self._model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            normalized = torch.nn.functional.normalize(pooled, dim=-1)
            matrix = normalized.cpu().tolist()
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Local Torch embedding inference failed") from exc
        return [tuple(float(val) for val in row) for row in matrix]

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Encode a single query string."""
        return self.embed_documents([query])[0]
