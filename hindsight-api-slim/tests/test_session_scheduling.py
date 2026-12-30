"""Opt-in scheduling for small shared inference servers. No model or database required."""

import asyncio
import json
from contextlib import AsyncExitStack, ExitStack
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from hindsight_api import metrics
from hindsight_api._cross_loop import CrossLoopSemaphore
from hindsight_api.config import HindsightConfig
from hindsight_api.engine import llm_wrapper
from hindsight_api.engine.sessions import service
from hindsight_api.engine.sessions.models import MomentRecord, ThoughtLog
from hindsight_api.engine.sessions.watch import WatchState
from hindsight_api.worker.background import mark_background_task


def test_default_limits_and_validation(monkeypatch):
    for key in (
        "SESSION_CHECK_MAX_QUEUED",
        "SESSION_THOUGHT_MAX_AGE_MS",
        "SESSION_CHECK_MIN_INTERVAL_MS",
        "SESSION_CHECK_MAX_CONCURRENT",
        "LLM_BACKGROUND_PRIORITY",
    ):
        monkeypatch.delenv("HINDSIGHT_API_" + key, raising=False)
    cfg = HindsightConfig.from_env()
    assert cfg.session_check_max_queued == -1
    assert cfg.session_check_min_interval_ms == cfg.session_check_max_concurrent == cfg.session_thought_max_age_ms == 0
    assert not cfg.llm_background_priority
    monkeypatch.setenv("HINDSIGHT_API_LLM_BACKGROUND_PRIORITY", "retain, session_check, consolidation")
    assert HindsightConfig.from_env().llm_background_priority == ("retain", "session_check", "consolidation")
    monkeypatch.setenv("HINDSIGHT_API_LLM_BACKGROUND_PRIORITY", "retain,retain,session_check")
    with pytest.raises(ValueError, match="LLM_BACKGROUND_PRIORITY"):
        HindsightConfig.from_env()


def test_interval_survives_reload_and_no_slot_leaks_on_error(monkeypatch):
    cfg = Mock(session_check_min_interval_ms=1000, session_check_max_concurrent=1, session_check_max_queued=0)
    monkeypatch.setattr(service, "get_config", lambda: cfg)
    monkeypatch.setattr(service, "llm_queue_depth", lambda: 0)
    s = service.SessionService(Mock())
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    state = WatchState()
    with pytest.raises(RuntimeError, match="failed"), ExitStack() as slots:
        assert s._admit_check(state, t, slots) is None
        assert s._admit_check(WatchState(), t, slots) == "check concurrency"
        raise RuntimeError("failed")
    state = WatchState.model_validate_json(state.model_dump_json())
    with ExitStack() as slots:
        assert s._admit_check(state, t.replace(tzinfo=None), slots) == "check interval"
        monkeypatch.setattr(service, "llm_queue_depth", lambda: 1)
        assert s._admit_check(state, t + timedelta(seconds=1), slots) == "LLM queue"
        monkeypatch.setattr(service, "llm_queue_depth", lambda: 0)
        assert s._admit_check(state, t + timedelta(seconds=1), slots) is None


async def test_priority_and_measurements_under_contention(monkeypatch):
    sem = CrossLoopSemaphore(1)
    monkeypatch.setattr(llm_wrapper, "_global_llm_semaphore", sem)
    monkeypatch.setattr(llm_wrapper, "_per_op_llm_semaphores", {})
    monkeypatch.setattr(llm_wrapper, "_llm_background_priority", ("retain", "consolidation", "session_check"))
    collector = Mock()
    monkeypatch.setattr(metrics, "get_metrics_collector", lambda: collector)
    order = []

    async def call(op: str) -> None:
        if op != "live":
            mark_background_task()
        if op == "session_check":
            llm_wrapper.session_check_active.set(True)
        async with AsyncExitStack() as stack:
            await llm_wrapper._acquire_permits(stack, "reflect" if op in ("live", "session_check") else op)
            order.append(op)

    async with sem:
        tasks = [asyncio.create_task(call(k)) for k in ["session_check", "consolidation", "retain", "live"]]
        cancelled = asyncio.create_task(call("retain"))
        await asyncio.sleep(0)
        assert llm_wrapper.llm_queue_depth() == 5
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert llm_wrapper.llm_queue_depth() == 4
    await asyncio.gather(*tasks)
    assert not sem.locked() and sem.queued == 0
    assert order == ["live", "retain", "consolidation", "session_check"]
    for op in ("reflect", "retain", "consolidation", "session_check"):
        calls = [c.args for c in collector.record_llm_permit.call_args_list if c.args[0] == op]
        assert all(c[1] == ("reflect" if op == "session_check" else op) for c in calls)
        assert [c[2] for c in calls] == [
            "queue",
            "service",
        ]


@pytest.mark.parametrize("poll", [True, False])
async def test_expiration_only_affects_first_delivery(monkeypatch, poll):
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(service, "_now", lambda: now)
    cfg = Mock(session_thought_max_age_ms=5000)
    monkeypatch.setattr(service, "get_config", lambda: cfg)
    note = ThoughtLog(seq=1, number=4, text="Rule", trigger="request", memory_ids=[], created_at=now)
    record = MomentRecord(
        at=now, started_at=now - timedelta(seconds=6), trigger="request", moment="Check this request", outcome="thought"
    )
    conn = Mock()
    conn.parse_json = json.loads

    def row():
        return {"thought": note.model_dump_json(), "record": record.model_dump_json()}

    conn.fetch = AsyncMock(return_value=[row()])
    assert not await service._thoughts(conn, "a", "s", delivery=True, lock=poll)
    assert await service._thoughts(conn, "a", "s")  # history is not the delivery queue
    note.delivered_at = now - timedelta(seconds=1)
    conn.fetch.return_value = [row()]
    assert await service._thoughts(conn, "a", "s", delivery=True, lock=poll)
    note.delivered_at = None
    record.started_at = now
    conn.fetch.return_value = [row()]
    assert await service._thoughts(conn, "a", "s", delivery=True, lock=poll)


def test_delivery_distinguishes_later_messages_from_later_tool_calls(monkeypatch):
    collector = Mock()
    monkeypatch.setattr(service, "get_metrics_collector", lambda: collector)
    now = datetime.now(timezone.utc)
    note = ThoughtLog(seq=1, number=4, text="Rule", trigger="request", memory_ids=[], created_at=now, turn_seq=3)
    for last_seq, last_tool in [(3, 2), (4, 2), (5, 4)]:
        service._mark_delivery(
            [note.model_copy()], now + timedelta(seconds=2), last_seq, WatchState(last_tool_seq=last_tool)
        )
    assert [c.args for c in collector.record_thought_delivery.call_args_list] == [
        (False, False, 2.0),
        (True, False, 2.0),
        (True, True, 2.0),
    ]
