"""FastAPI internal routers supporting standalone embedder, retriever, agent roles."""

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter

from traffic_law_qa.adapters.http.schemas import (
    AgentRunRequestSchema,
    EncodeRequestSchema,
    EncodeResponseSchema,
    RetrieveRequestSchema,
)
from traffic_law_qa.domain.value_objects import LegalSource
from traffic_law_qa.ports.driving_port import RetrievalUseCasePort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort


def build_internal_router(
    embedder: DenseEmbeddingPort | None = None,
    retriever: RetrievalUseCasePort | None = None,
    agent: LegalAgentPort | None = None,
) -> APIRouter:
    """Create internal microservice endpoints (/encode, /retrieve, /run)."""
    router = APIRouter(tags=["internal"])

    if embedder is not None:

        @router.post("/encode", response_model=EncodeResponseSchema)
        def encode_texts(body: EncodeRequestSchema) -> EncodeResponseSchema:
            vectors = embedder.embed_documents(body.texts)
            return EncodeResponseSchema(
                embeddings=[list(vec) for vec in vectors],
                dim=embedder.dimension,
            )

    if retriever is not None:

        @router.post("/retrieve")
        def retrieve_provisions(body: RetrieveRequestSchema) -> dict[str, Any]:
            source = LegalSource(body.source) if body.source is not None else None
            outcome = retriever.retrieve(body.query, top_k=body.top_k, source=source)
            return {
                "query": outcome.query,
                "source_used": str(outcome.source),
                "results": [
                    {**asdict(chunk), "referenced_dieu": list(chunk.referenced_dieu)}
                    for chunk in outcome.results
                ],
            }

    if agent is not None:

        @router.post("/run")
        def run_agent(body: AgentRunRequestSchema) -> dict[str, Any]:
            answer = agent.answer_complex_query(body.query)
            return {
                "query": answer.query,
                "answer": answer.answer,
                "citations": list(answer.citations),
            }

    return router
