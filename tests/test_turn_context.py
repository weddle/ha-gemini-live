"""Exercise GPT turn delivery without installing a context integration."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gemini_live.const import OPENAI_SYSTEM_INSTRUCTION
from gemini_live.live import LiveToolResponse
from gemini_live.openai import OpenAIRealtimeSession
from gemini_live.runtime import LiveSessionManager
from gemini_live.turn_context import prepare_turn
from homeassistant.helpers import llm
from test_openai import _FakeWebSocket, _make_config
from test_openai_refresh import caller, client_for, updated


def source(value="temperature=0"):
    return SimpleNamespace(
        id="example",
        async_get_turn_context=AsyncMock(return_value=value),
        turn_context_scope=lambda ctx: ("lean", True) if value is not None else None,
    )


def combined(*sources):
    return SimpleNamespace(
        api=Mock(spec=llm.MergedAPI, llm_apis=sources),
        api_prompt="Fixed guide",
        llm_context=caller(),
        tools=[],
    )


def config(**kw):
    return _make_config(
        system_instruction=OPENAI_SYSTEM_INSTRUCTION + "\n\nFixed guide", **kw
    )


async def test_only_first_real_input_and_no_tool_reinjection():
    ws = _FakeWebSocket([updated("ready")])
    manager = LiveSessionManager()
    client = client_for(ws)
    settings = config()
    api = combined(source())
    observation = prepare_turn(api, settings, "")
    api.api.llm_apis[0].async_get_turn_context.assert_not_awaited()
    assert "temperature=0" not in settings.system_instruction
    assert "Always call the appropriate tool" not in settings.system_instruction
    async with manager.acquire(
        "one", client, settings, turn_context=observation
    ) as session:
        # Simulate a state change from the preceding turn after setup.
        api.api.llm_apis[0].async_get_turn_context.return_value = "temperature=2"
        await session.send_audio(bytes(64))
        await session.send_audio(bytes(128))
        await session.end_audio()
        await session.send_tool_responses(
            [LiveToolResponse("light", "abc", {"ok": True})]
        )
    assert [event["type"] for event in ws.sent] == [
        "session.update",
        "conversation.item.create",
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "response.create",
        "conversation.item.create",
        "response.create",
    ]
    assert ws.sent[1]["item"]["role"] == "system"
    assert ws.sent[1]["item"]["content"][0]["text"].endswith("temperature=2")
    assert ws.sent[6]["item"]["type"] == "function_call_output"
    api.api.llm_apis[0].async_get_turn_context.assert_awaited_once_with(api.llm_context)
    await manager.async_close_all()


async def test_silent_turn_and_scope_change():
    ws1, ws2 = (_FakeWebSocket([updated("ready")]) for _ in range(2))
    manager = LiveSessionManager()
    client = client_for(ws1, ws2)
    settings = config(turn_context_scope=("lean",))
    unsent = AsyncMock(return_value="unsent")
    async with manager.acquire("a", client, settings, turn_context=unsent):
        pass
    unsent.assert_not_awaited()
    assert [f["type"] for f in ws1.sent] == ["session.update"]
    async with manager.acquire(
        "a", client, settings, turn_context=AsyncMock(return_value="current")
    ) as session:
        await session.send_text("Gemini, what time is it?")
    assert "unsent" not in str(ws1.sent)
    assert [f["item"]["role"] for f in ws1.sent if "item" in f] == ["system", "user"]
    assert ws1.sent[1]["item"]["content"][0]["text"] == "current"
    settings.turn_context_scope = ()
    async with manager.acquire("a", client, settings) as session:
        await session.send_text("Gemini")
    assert ws1.closed and "current" not in str(ws2.sent)
    assert ws2.sent[1]["item"]["role"] == "user"
    await manager.async_close_all()


async def test_no_implicit_participation():
    for api in (None, combined(SimpleNamespace(id="blank")), combined(source(None))):
        settings = config()
        assert prepare_turn(api, settings, "") is None
        assert settings == config()
    src = source()
    assert prepare_turn(combined(src), config(support_barge_in=True), "") is None
    src.async_get_turn_context.assert_not_awaited()


async def test_partial_failure_keeps_other_sources_and_non_sensitive_logging(caplog):
    bad = source()
    bad.async_get_turn_context.side_effect = ValueError("private data")
    settings = config()
    render = prepare_turn(
        combined(source("zero=0"), bad, source("mode=off")), settings, ""
    )
    result = await render()
    assert result.endswith("zero=0\nmode=off")
    assert "private data" not in caplog.text
    assert "private data" not in str(settings)
    assert "Fixed guide" in settings.system_instruction


@pytest.mark.parametrize("value", ["", "  ", "x" * 4097])
async def test_explicit_empty_or_over_budget_marker(value):
    render = prepare_turn(combined(source(value)), config(), "")
    result = await render()
    assert "No current observations" in result and "x" * 100 not in result


async def test_cancelled_input_cannot_leak_into_another_turn():
    ws = _FakeWebSocket([])
    session = OpenAIRealtimeSession(ws)
    session.stage_turn_context(AsyncMock(return_value="previous"))
    session.stage_turn_context(None)
    await session.send_text("a real question")
    assert len(ws.sent) == 2 and ws.sent[0]["item"]["role"] == "user"


async def test_changed_scope_before_input_can_only_omit():
    selected = source("restricted")
    scope = ["rich", True]
    selected.turn_context_scope = lambda ctx: tuple(scope)
    render = prepare_turn(combined(selected), config(), "")
    scope[:] = ["native", False]
    assert "No current observations" in await render()
    selected.async_get_turn_context.assert_not_awaited()


async def test_unknown_or_ambiguous_policy_and_custom_text_stay_intact():
    from homeassistant.components.homeassistant.llm import (
        DYNAMIC_CONTEXT_PROMPT,
        GetLiveContextTool,
    )
    from homeassistant.components.llm import AssistAPI

    custom = "My own policy. " + DYNAMIC_CONTEXT_PROMPT
    native = DYNAMIC_CONTEXT_PROMPT + "\nStatic Context: An overview of the areas"
    for fragment in (native + native, DYNAMIC_CONTEXT_PROMPT, "New Core wording"):
        api = combined(AssistAPI(None), source())
        api.tools = [GetLiveContextTool()]
        api.api_prompt = (
            'Follow these instructions for tools from "assist" ():\n' + fragment
        )
        original = custom + "\n\n" + api.api_prompt
        settings = _make_config(system_instruction=original)
        render = prepare_turn(api, settings, custom)
        assert settings.system_instruction.startswith(original)
        assert "temperature=0" in await render()
