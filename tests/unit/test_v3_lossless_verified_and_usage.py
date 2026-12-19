"""V3 P0 tests: lossless streaming singleflight, pre-flush legal verification, & real usage."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.application.async_stream_orchestrator import stream_incremental_tokens_async
from traffic_law_qa.application.streaming_singleflight import AsyncStreamingSingleflight
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.model_registry import TokenUsage, resolve_endpoint_spec
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty


def test_lossless_singleflight_slow_consumer_and_late_subscriber_beyond_buffer() -> None:
    async def _run() -> None:
        sf = AsyncStreamingSingleflight(
            enabled=True,
            max_buffer_events=16,
            subscriber_queue_size=8,
        )
        stream_launches = 0

        async def _long_stream() -> AsyncIterator[dict[str, object]]:
            nonlocal stream_launches
            stream_launches += 1
            for idx in range(25):
                await asyncio.sleep(0.002)
                yield {"v": 1, "event": "delta", "content": f"t{idx}-"}
            yield {"v": 1, "event": "done"}

        expected_text = "".join(f"t{i}-" for i in range(25))

        async def _healthy_consumer() -> tuple[str, list[int]]:
            parts: list[str] = []
            seqs: list[int] = []
            async for ev in sf.subscribe_or_lead("long-key", _long_stream):
                if isinstance(ev.get("seq"), int):
                    seqs.append(int(ev["seq"]))
                if ev.get("event") == "delta":
                    parts.append(str(ev["content"]))
            return "".join(parts), seqs

        async def _slow_consumer() -> list[dict[str, object]]:
            events: list[dict[str, object]] = []
            async for ev in sf.subscribe_or_lead("long-key", _long_stream):
                events.append(ev)
                await asyncio.sleep(0.03)
            return events

        # Launch healthy leader + healthy follower + intentionally slow consumer
        healthy_1 = asyncio.create_task(_healthy_consumer())
        healthy_2 = asyncio.create_task(_healthy_consumer())
        slow = asyncio.create_task(_slow_consumer())

        # Wait until leader has emitted > 16 events (truncating replay buffer), then join late
        await asyncio.sleep(0.045)
        late_text, late_seqs = await _healthy_consumer()

        text1, seqs1 = await healthy_1
        text2, seqs2 = await healthy_2
        slow_events = await slow

        assert text1 == expected_text
        assert text2 == expected_text
        assert seqs1 == list(range(1, len(seqs1) + 1))
        assert seqs2 == list(range(1, len(seqs2) + 1))
        # Late subscriber isolated onto a dedicated lossless stream and received 100% of tokens
        assert late_text == expected_text
        assert late_seqs == list(range(1, len(late_seqs) + 1))
        assert stream_launches == 2
        # Slow consumer received explicit overflow error instead of silently losing tokens
        assert any(
            ev.get("event") == "error" and ev.get("code") == "slow_consumer_overflow"
            for ev in slow_events
        )

    asyncio.run(_run())


def test_pre_flush_verified_streaming_blocks_hallucinated_fine_before_emission() -> None:
    evidence = (
        RetrievedChunk(
            chunk_id="nd168_d7_k7",
            score=0.95,
            loai_van_ban="nghi_dinh",
            so_hieu="168/2024/NĐ-CP",
            dieu_so=7,
            khoan_so=7,
            muc_phat_tu=4_000_000,
            muc_phat_den=6_000_000,
            text="Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với xe mô tô vượt đèn đỏ.",
        ),
    )

    async def _hallucinated_stream() -> AsyncIterator[str]:
        yield "Theo Điều 7 Khoản 7, "
        yield "mức phạt là 99.000.000 đồng."

    async def _grounded_stream() -> AsyncIterator[str]:
        yield "Theo Điều 7 Khoản 7 Nghị định 168/2024/NĐ-CP, "
        yield "phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng."

    def _fallback() -> Answer:
        return Answer(
            query="q",
            answer="Căn cứ Điều 7 Khoản 7: phạt từ 4.000.000 đồng đến 6.000.000 đồng.",
            query_class=QueryClass.COMPLEX_LEGAL,
        )

    async def _run() -> None:
        cached_calls: list[Answer] = []
        hallucinated_events = [
            ev
            async for ev in stream_incremental_tokens_async(
                cleaned="xe máy vượt đèn đỏ phạt bao nhiêu",
                query_class=QueryClass.COMPLEX_LEGAL,
                difficulty=QueryDifficulty.MEDIUM,
                citations=("NĐ 168/2024 Điều 7 Khoản 7",),
                evidence_chunks=evidence,
                token_stream_factory=_hallucinated_stream,
                fallback_formatter=_fallback,
                on_complete=cached_calls.append,
                start_total=0.0,
                cache_ms=1.0,
                classify_ms=1.0,
                retrieve_ms=2.0,
                analyzed=None,
                injection_detected=False,
                usage_provider=lambda: TokenUsage(source="unavailable"),
            )
        ]
        emitted_text = "".join(
            str(ev["content"]) for ev in hallucinated_events if ev.get("event") == "delta"
        )
        # Hallucinated 99.000.000 figure MUST NEVER be emitted to the user
        assert "99.000.000" not in emitted_text
        assert "4.000.000" in emitted_text
        assert not cached_calls
        done_h = [ev for ev in hallucinated_events if ev.get("event") == "done"][-1]
        assert done_h["verification_status"] == "extractive_fallback"

        real_usage = TokenUsage(
            prompt_tokens=1800,
            completion_tokens=42,
            reasoning_tokens=120,
            cached_input_tokens=600,
            source="provider_usage",
        )
        grounded_events = [
            ev
            async for ev in stream_incremental_tokens_async(
                cleaned="xe máy vượt đèn đỏ phạt bao nhiêu",
                query_class=QueryClass.COMPLEX_LEGAL,
                difficulty=QueryDifficulty.MEDIUM,
                citations=("NĐ 168/2024 Điều 7 Khoản 7",),
                evidence_chunks=evidence,
                token_stream_factory=_grounded_stream,
                fallback_formatter=_fallback,
                on_complete=cached_calls.append,
                start_total=0.0,
                cache_ms=1.0,
                classify_ms=1.0,
                retrieve_ms=2.0,
                analyzed=None,
                injection_detected=False,
                usage_provider=lambda: real_usage,
            )
        ]
        done_g = [ev for ev in grounded_events if ev.get("event") == "done"][-1]
        assert done_g["verification_status"] == "verified"
        assert done_g["output_tokens"] == 42
        assert done_g["delta_count"] == 1
        assert isinstance(done_g["usage"], dict)
        assert done_g["usage"]["source"] == "provider_usage"
        assert done_g["usage"]["reasoning_tokens"] == 120
        assert len(cached_calls) == 1

    asyncio.run(_run())


def test_deepseek_adaptive_thinking_strips_reasoning_and_captures_real_usage() -> None:
    recorded_kwargs: list[dict[str, Any]] = []

    class _Chunk:
        def __init__(
            self,
            content: str | None = None,
            reasoning: str | None = None,
            usage: dict[str, Any] | None = None,
        ) -> None:
            if content is None and reasoning is None:
                self.choices: list[Any] = []
            else:
                delta = MagicMock()
                delta.content = content
                delta.reasoning_content = reasoning
                self.choices = [MagicMock(delta=delta)]
            self.usage = usage

    async def _fake_acompletion(**kwargs: Any) -> Any:
        recorded_kwargs.append(dict(kwargs))

        async def _stream() -> AsyncIterator[Any]:
            yield _Chunk(content=None, reasoning="Internal secret CoT reasoning...")
            yield _Chunk(content="Phạt từ 4.000.000 đến 6.000.000 đồng.")
            yield _Chunk(
                usage={
                    "prompt_tokens": 1800,
                    "completion_tokens": 350,
                    "prompt_cache_hit_tokens": 500,
                    "completion_tokens_details": {"reasoning_tokens": 200},
                }
            )

        return _stream()

    hard_adapter = LiteLLMGenerationAdapter(
        model="deepseek/deepseek-flash",
        fallback_model="dashscope/qwen3.8-flash",
        api_base="http://should-not-leak:8080/v1",
        timeout_seconds=20.0,
        max_output_tokens=1024,
        temperature=0.0,
        num_retries=0,
        completion_fn=MagicMock(),
        acompletion_fn=_fake_acompletion,
        thinking_mode="enabled",
    )
    medium_adapter = LiteLLMGenerationAdapter(
        model="deepseek/deepseek-flash",
        timeout_seconds=20.0,
        max_output_tokens=512,
        temperature=0.0,
        num_retries=0,
        completion_fn=MagicMock(),
        acompletion_fn=_fake_acompletion,
        thinking_mode="disabled",
    )

    async def _run() -> None:
        hard_out = "".join([t async for t in hard_adapter.generate_stream_async("hard prompt")])
        hard_usage = hard_adapter.consume_last_usage()
        med_out = "".join([t async for t in medium_adapter.generate_stream_async("medium prompt")])
        assert "Internal secret CoT" not in hard_out
        assert hard_out == "Phạt từ 4.000.000 đến 6.000.000 đồng."
        assert med_out == hard_out
        assert hard_usage.source == "provider_usage"
        assert hard_usage.prompt_tokens == 1800
        assert hard_usage.completion_tokens == 350
        assert hard_usage.reasoning_tokens == 200
        assert hard_usage.cached_input_tokens == 500

    asyncio.run(_run())
    # Hard route: thinking enabled, no temperature, no leaked GPU api_base, include_usage=True
    assert recorded_kwargs[0]["extra_body"] == {"thinking": {"type": "enabled"}}
    assert "temperature" not in recorded_kwargs[0]
    assert "api_base" not in recorded_kwargs[0]
    assert recorded_kwargs[0]["stream_options"] == {"include_usage": True}
    # Medium route: thinking disabled, temperature preserved
    assert recorded_kwargs[1]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert recorded_kwargs[1]["temperature"] == 0.0

    # Verify versioned pricing registry calculations (DeepSeek peak vs off-peak, Qwen3.7, GPT-6.1)
    ds = resolve_endpoint_spec("deepseek/deepseek-flash")
    q37 = resolve_endpoint_spec("dashscope/qwen3.7-flash")
    gpt = resolve_endpoint_spec("openai/gpt-6.1-terra")
    assert ds.estimate_cost_usd(1800, 350, off_peak=True) < ds.estimate_cost_usd(1800, 350)
    assert q37.estimate_cost_usd(1800, 350) < ds.estimate_cost_usd(1800, 350, off_peak=True)
    assert gpt.estimate_cost_usd(1800, 350) > ds.estimate_cost_usd(1800, 350)
    assert ds.compute_usage_cost_usd(TokenUsage(source="unavailable")) is None
