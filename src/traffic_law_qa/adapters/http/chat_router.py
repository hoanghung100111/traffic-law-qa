"""FastAPI router serving authenticated user-scoped chat session endpoints."""

from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Query, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from traffic_law_qa.adapters.http.schemas import (
    ChatMessageCreateSchema,
    SessionCreateSchema,
    SessionRenameSchema,
)
from traffic_law_qa.domain.exceptions import AuthenticationError, RateLimitError
from traffic_law_qa.ports.driving_port import ChatUseCasePort
from traffic_law_qa.ports.security_port import RateLimiterPort, TokenVerifierPort

_bearer_scheme = HTTPBearer(auto_error=False)


def build_chat_router(
    chat_use_case: ChatUseCasePort | None,
    token_verifier: TokenVerifierPort,
    rate_limiter: RateLimiterPort,
    chat_limit_per_window: int,
    rate_window_seconds: int,
) -> APIRouter:
    """Create authenticated /chat router delegating ownership logic to ChatUseCasePort."""
    router = APIRouter(prefix="/chat", tags=["chat"])

    def require_user(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    ) -> str:
        if credentials is None:
            raise AuthenticationError("Authentication required")
        return token_verifier.verify_bearer_token(credentials.credentials)

    def ensure_chat() -> ChatUseCasePort:
        if chat_use_case is None:
            from traffic_law_qa.domain.exceptions import DependencyUnavailableError

            raise DependencyUnavailableError("Chat persistence is disabled")
        return chat_use_case

    @router.get("/sessions")
    def list_sessions(user_id: Annotated[str, Depends(require_user)]) -> list[dict[str, Any]]:
        sessions = ensure_chat().list_sessions(user_id)
        return [
            {
                "id": s.id,
                "title": s.title,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
            }
            for s in sessions
        ]

    @router.get("/sessions/page")
    def page_sessions(
        response: Response,
        user_id: Annotated[str, Depends(require_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 30,
        cursor: Annotated[str | None, Query(min_length=1, max_length=512)] = None,
    ) -> dict[str, Any]:
        page = ensure_chat().page_sessions(user_id, limit=limit, cursor=cursor)
        response.headers["Cache-Control"] = "no-store"
        return {
            "items": [
                {
                    "id": s.id,
                    "title": s.title,
                    "created_at": s.created_at,
                    "updated_at": s.updated_at,
                }
                for s in page.items
            ],
            "next_cursor": page.next_cursor,
        }

    @router.post("/sessions", status_code=201)
    def create_session(
        body: SessionCreateSchema,
        user_id: Annotated[str, Depends(require_user)],
    ) -> dict[str, str]:
        created = ensure_chat().create_session(user_id, body.title)
        return {"id": created.id, "title": created.title, "created_at": created.created_at}

    @router.patch("/sessions/{session_id}")
    def rename_session(
        session_id: str,
        body: SessionRenameSchema,
        user_id: Annotated[str, Depends(require_user)],
    ) -> dict[str, str]:
        renamed = ensure_chat().rename_session(user_id, session_id, body.title)
        return {"id": renamed.id, "title": renamed.title}

    @router.delete("/sessions/{session_id}", status_code=204)
    def delete_session(
        session_id: str,
        user_id: Annotated[str, Depends(require_user)],
    ) -> Response:
        ensure_chat().delete_session(user_id, session_id)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @router.get("/sessions/{session_id}/messages")
    def list_messages(
        session_id: str,
        user_id: Annotated[str, Depends(require_user)],
    ) -> list[dict[str, Any]]:
        messages = ensure_chat().list_messages(user_id, session_id)
        return [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "citations": list(m.citations),
                "created_at": m.created_at,
            }
            for m in messages
        ]

    @router.get("/sessions/{session_id}/messages/page")
    def page_messages(
        session_id: str,
        response: Response,
        user_id: Annotated[str, Depends(require_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        cursor: Annotated[str | None, Query(min_length=1, max_length=512)] = None,
    ) -> dict[str, Any]:
        page = ensure_chat().page_messages(user_id, session_id, limit=limit, cursor=cursor)
        response.headers["Cache-Control"] = "no-store"
        return {
            "items": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "citations": list(m.citations),
                    "created_at": m.created_at,
                }
                for m in page.items
            ],
            "next_cursor": page.next_cursor,
        }

    @router.post("/sessions/{session_id}/messages")
    def send_message(
        session_id: str,
        body: ChatMessageCreateSchema,
        user_id: Annotated[str, Depends(require_user)],
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict[str, Any]:
        decision = rate_limiter.allow_request(
            key=f"chat:{user_id}",
            limit=chat_limit_per_window,
            window_seconds=rate_window_seconds,
        )
        if not decision.allowed:
            raise RateLimitError(
                "Chat rate limit exceeded",
                retry_after_seconds=decision.retry_after_seconds,
            )
        answer = ensure_chat().send_message(
            user_id, session_id, body.query, idempotency_key=idempotency_key
        )
        return {
            "answer": answer.answer,
            "citations": list(answer.citations),
            "query_class": str(answer.query_class),
            "difficulty": answer.difficulty,
            "latency_ms": answer.timings.total_ms,
            "stage_timings_ms": {k: float(v) for k, v in asdict(answer.timings).items()},
        }

    return router
