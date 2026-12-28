"""Verify session-owned deltas using a synthetic Realtime peer."""

import json
from unittest.mock import AsyncMock

import pytest
from gemini_live.live import LiveToolResponse, TurnSnapshot
from gemini_live.observations import ObservationHistory
from gemini_live.openai import OpenAIRealtimeSession
from test_openai import _FakeWebSocket


def payload(item):
    return json.loads(item["content"][0]["text"].split("\n", 1)[1])


def acknowledge(history, item):
    history.observe({"type": "conversation.item.done", "item": item})


def test_incremental_typed_changes_and_invalidation():
    history = ObservationHistory()
    fields = {"time": "14:35", "outside": 42, "inside": 71, "lights": False}
    first = history.prepare(TurnSnapshot("incremental", fields))
    assert payload(first) == {"revision": 1, "snapshot": fields}
    acknowledge(history, first)
    second = history.prepare(
        TurnSnapshot("incremental", {"time": "14:35", "inside": 71, "lights": 0})
    )
    assert payload(second) == {
        "base": 1,
        "revision": 2,
        "delta": {"time": "14:35", "lights": 0},
        "remove": ["outside"],
    }
    acknowledge(history, second)
    empty = history.prepare(TurnSnapshot("incremental", {}))
    assert payload(empty)["snapshot"] == {}
    acknowledge(history, empty)
    assert "snapshot" in payload(history.prepare(TurnSnapshot("incremental", fields)))


@pytest.mark.parametrize(
    "event",
    [
        {"type": "error"},
        {"type": "conversation.item.deleted"},
        {"type": "conversation.item.truncated"},
        {"type": "response.done", "response": {"status": "cancelled"}},
    ],
)
def test_rebaseline_after_loss(event):
    history = ObservationHistory()
    sample = TurnSnapshot("incremental", {"a": 1})
    sent = history.prepare(sample)
    acknowledge(history, sent)
    history.observe(event)
    acknowledge(history, sent)
    assert "snapshot" in payload(history.prepare(sample))


def test_hybrid_and_unconfirmed_baseline():
    history = ObservationHistory()
    sample = TurnSnapshot("hybrid", {"a": "off"})
    lost = history.prepare(sample)
    again = history.prepare(sample)
    assert "snapshot" in payload(again)
    acknowledge(history, lost)
    for turn in range(11):
        item = history.prepare(sample)
        assert ("snapshot" in payload(item)) == (turn % 5 == 0)
        acknowledge(history, item)


async def test_tool_forces_next_snapshot_and_reconnect_is_isolated():
    sample = TurnSnapshot("incremental", {"light": "off"})
    ws = _FakeWebSocket([])
    session = OpenAIRealtimeSession(ws)
    for n in range(3):
        session.stage_turn_context(AsyncMock(return_value=sample))
        await session.send_text("synthetic")
        item = ws.sent[-3]["item"]
        assert ("snapshot" in payload(item)) == (n != 1)
        ws._incoming.append({"type": "conversation.item.added", "item": item})
        await session._receive_event()
        if n == 1:
            await session.send_tool_responses(
                [LiveToolResponse("light", "id", {"accepted": True})]
            )
            sample = TurnSnapshot("incremental", {"light": "on"})
    assert payload(item)["snapshot"] == {"light": "on"}
    other = OpenAIRealtimeSession(ws)
    other.stage_turn_context(AsyncMock(return_value=sample))
    await other.send_audio(bytes(64))
    assert payload(ws.sent[-2]["item"])["revision"] == 1
