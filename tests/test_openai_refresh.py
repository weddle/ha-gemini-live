"""OpenAI prompt refresh at the boundary between two live turns."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from gemini_live.live import LiveTool, LiveToolResponse
from gemini_live.openai import OpenAIRealtimeClient
from gemini_live.runtime import LiveSessionManager
from homeassistant.core import Context
from homeassistant.helpers.llm import LLMContext
from test_openai import _FakeWebSocket, _make_config


def updated(text):
    return {"type": "session.updated", "session": {"instructions": text}}


def client_for(*sockets):
    http = SimpleNamespace(ws_connect=AsyncMock(side_effect=sockets))
    return OpenAIRealtimeClient(http, "offline")


def caller(device="satellite", user="user", agent="agent"):
    return LLMContext(
        platform="gemini_live",
        context=Context(user_id=user),
        device_id=device,
        language="en",
        assistant="conversation",
        agent_id=agent,
    )


@pytest.mark.parametrize("barge_in", [False, True])
async def test_update_before_audio_without_reopening_or_adding_chat_items(barge_in):
    ws = _FakeWebSocket(
        [
            updated("first"),
            {"type": "rate_limits.updated"},
            updated("second"),
            updated(""),
        ]
    )
    manager = LiveSessionManager()
    client = client_for(ws)
    for prompt in ("first", "second", "second", ""):
        config = _make_config(system_instruction=prompt, support_barge_in=barge_in)
        async with manager.acquire(
            "one", client, config, llm_context=caller()
        ) as session:
            await session.send_audio(bytes(3200))
    assert [e["type"] for e in ws.sent] == [
        "session.update",
        "input_audio_buffer.append",
        "session.update",
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "session.update",
        "input_audio_buffer.append",
    ]
    assert ws.sent[2]["session"] == {"type": "realtime", "instructions": "second"}
    assert ws.sent[5]["session"] == {"type": "realtime", "instructions": ""}
    assert not ws.closed
    await manager.async_close_all()
    assert ws.closed


async def test_new_instructions_apply_to_text_and_tool_continuation():
    ws = _FakeWebSocket([updated("first"), updated("second")])
    manager = LiveSessionManager()
    client = client_for(ws)
    async with manager.acquire(
        "one", client, _make_config(system_instruction="first")
    ) as first:
        await first.send_text("first question")
    async with manager.acquire(
        "one", client, _make_config(system_instruction="second")
    ) as second:
        assert first is second
        await second.send_text("next question")
        await second.send_tool_responses(
            [LiveToolResponse("read", "call", {"ok": True})]
        )
    assert [e["type"] for e in ws.sent[3:]] == [
        "session.update",
        "conversation.item.create",
        "response.create",
        "conversation.item.create",
        "response.create",
    ]
    assert ws.sent[4]["item"]["content"][0]["text"] == "next question"
    assert ws.sent[6]["item"]["type"] == "function_call_output"
    await manager.async_close_all()


@pytest.mark.parametrize(
    "events",
    [
        [{"type": "error", "error": {"message": "sensitive details"}}],
        [updated("previous")],
        [{"type": "response.created"}, updated("new")],
        [{"type": "session.updated"}],
        [],  # Socket closed before acknowledging the update.
    ],
)
async def test_unconfirmed_update_reconnects_with_current_prompt(events, caplog):
    old = _FakeWebSocket([updated("previous"), *events])
    fresh = _FakeWebSocket([updated("new")])
    client = client_for(old, fresh)
    manager = LiveSessionManager()
    async with manager.acquire(
        "chat", client, _make_config(system_instruction="previous")
    ):
        pass
    async with manager.acquire(
        "chat", client, _make_config(system_instruction="new")
    ) as session:
        assert old.closed
        await session.send_text("next")
    assert fresh.sent[0]["session"]["instructions"] == "new"
    assert fresh.sent[1]["type"] == "conversation.item.create"
    assert "sensitive details" not in caplog.text
    await manager.async_close_all()


@pytest.mark.parametrize("cancel", [False, True])
async def test_update_timeout_or_cancellation_discards_uncertain_connection(
    monkeypatch, cancel
):
    old = _FakeWebSocket([updated("first")])
    fresh = _FakeWebSocket([updated("second")])
    client = client_for(old, fresh)
    manager = LiveSessionManager()
    async with manager.acquire(
        "chat", client, _make_config(system_instruction="first")
    ):
        pass

    waiting = asyncio.Event()

    async def stall():
        waiting.set()
        await asyncio.Future()

    async def follow_up():
        async with manager.acquire(
            "chat", client, _make_config(system_instruction="second")
        ):
            assert old.closed

    monkeypatch.setattr(old, "receive", stall)
    if cancel:
        task = asyncio.create_task(follow_up())
        await asyncio.wait_for(waiting.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert old.closed and not fresh.sent
    else:
        monkeypatch.setattr("gemini_live.openai._INSTRUCTION_UPDATE_TIMEOUT", 0.01)
    await asyncio.wait_for(follow_up(), 1)
    assert waiting.is_set() and fresh.sent[0]["session"]["instructions"] == "second"
    await manager.async_close_all()


@pytest.mark.parametrize(
    "changed",
    [
        {"device": "other"},
        {"user": "other"},
        {"user": None},
        {"agent": "other"},
        {"api_id": "assist"},
        {"model": "other"},
        {"voice": "other"},
        {"tools": [LiveTool("new", "new")]},
        {"support_barge_in": True},
    ],
)
async def test_new_scope_or_settings_require_fresh_history(changed):
    old, fresh = _FakeWebSocket([updated("first")]), _FakeWebSocket([updated("first")])
    manager = LiveSessionManager()
    client = client_for(old, fresh)
    for changes in ({}, changed.copy()):
        ids = {k: changes.pop(k) for k in ("user", "device", "agent") if k in changes}
        api_id = changes.pop("api_id", "assist|guide")
        config = _make_config(system_instruction="first", **changes)
        async with manager.acquire(
            "one", client, config, llm_context=caller(**ids), api_id=api_id
        ):
            pass
    assert old.closed and len(old.sent) == len(fresh.sent) == 1
    await manager.async_close_all()


async def test_other_providers_reconnect_for_new_instructions():
    first, second = SimpleNamespace(is_open=True), SimpleNamespace(is_open=True)
    contexts = [
        SimpleNamespace(__aenter__=AsyncMock(return_value=s), __aexit__=AsyncMock())
        for s in (first, second)
    ]
    manager = LiveSessionManager()
    entries = iter(contexts)
    client = SimpleNamespace(connect=lambda _config: next(entries))
    for prompt, expected in (("a", first), ("b", second)):
        async with manager.acquire(
            "one", client, _make_config(system_instruction=prompt)
        ) as session:
            assert session is expected
    contexts[0].__aexit__.assert_awaited_once()
    await manager.async_close_all()


async def test_update_waits_for_ack_without_blocking_another_conversation(monkeypatch):
    waiting, release = asyncio.Event(), asyncio.Event()
    first = _FakeWebSocket([updated("first"), updated("second")])
    other = _FakeWebSocket([updated("other")])
    manager = LiveSessionManager()
    client = client_for(first, other)
    async with manager.acquire("a", client, _make_config(system_instruction="first")):
        pass

    receive = first.receive

    async def delayed_ack():
        waiting.set()
        await release.wait()
        return await receive()

    async def next_turn():
        async with manager.acquire(
            "a", client, _make_config(system_instruction="second")
        ) as session:
            await session.send_text("follow up")

    monkeypatch.setattr(first, "receive", delayed_ack)
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        group.create_task(next_turn())
        await waiting.wait()
        async with manager.acquire(
            "b", client, _make_config(system_instruction="other")
        ) as session:
            await session.send_text("unrelated")
        assert [e["type"] for e in first.sent] == ["session.update", "session.update"]
        assert other.sent[1]["item"]["content"][0]["text"] == "unrelated"
        release.set()
    assert first.sent[2]["item"]["content"][0]["text"] == "follow up"
    await manager.async_close_all()
