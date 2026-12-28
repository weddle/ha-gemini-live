"""Exercise GPT voice modes through Core's actual Assist and TTS handoff."""

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gemini_live.config_flow import _provider_schema
from gemini_live.const import (
    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
    CONF_GPT_RESPONSE_MODE,
    CONF_TRANSCRIBE_GPT,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    gpt_response_mode,
)
from gemini_live.conversation import GPTRealtimeConversationAgent, _adaptive_speech
from gemini_live.live import LiveEvent, LiveToolCall
from gemini_live.runtime import AudioStream, TurnStore
from gemini_live.stt import GPTRealtimeSTT
from gemini_live.tts import GPTRealtimeTTS
from homeassistant.components import conversation, tts
from homeassistant.components.assist_pipeline.default_pipeline import (
    PipelineConversationData,
    _DefaultPipelineProcessor,
)
from homeassistant.components.conversation.chat_log import (
    DATA_CHAT_LOGS,
    current_chat_log,
)
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import Context
from homeassistant.helpers import chat_session
from test_stt_barge_in import (
    AUDIO_A,
    AUDIO_B,
    MIC_CHUNK,
    FakeHass,
    MicStream,
    ScriptedClient,
    ScriptedSession,
    _bind_client,
    _make_entity,
    _metadata,
)

KEY = re.compile(r"\[-- gemini live -- [0-9a-f]{32}\]")
QUESTION = "What is Gemini?"
ANSWER = "Gemini is a constellation."


@pytest.mark.parametrize(
    "config, expected",
    [
        ({}, "fast"),
        ({CONF_TRANSCRIBE_GPT: False}, "fast"),
        ({CONF_TRANSCRIBE_GPT: True}, "transcript"),
        ({CONF_TRANSCRIBE_GPT: True, CONF_GPT_RESPONSE_MODE: "fast"}, "fast"),
        ({CONF_TRANSCRIBE_GPT: False, CONF_GPT_RESPONSE_MODE: "adaptive"}, "adaptive"),
        ({CONF_GPT_RESPONSE_MODE: "unknown"}, "fast"),
    ],
)
def test_gpt_mode_schema(config, expected):
    schema = _provider_schema(PROVIDER_OPENAI, config)
    assert CONF_TRANSCRIBE_GPT not in schema.schema
    assert CONF_GPT_RESPONSE_MODE not in _provider_schema(PROVIDER_GEMINI).schema
    assert gpt_response_mode(config) == expected
    marker = next(k for k in schema.schema if k.schema == CONF_GPT_RESPONSE_MODE)
    assert marker.default() == expected
    assert schema.schema[marker].config["options"] == ["fast", "adaptive", "transcript"]


class Reply(ScriptedSession):
    """Hold back the transcript and follow-up tool until the test releases them."""

    def __init__(self, answer, interrupt=False):
        super().__init__(support_barge_in=False)
        self.answer = answer
        self.interrupt = interrupt

    async def receive(self):
        yield LiveEvent(input_transcript=QUESTION)
        if self.interrupt:
            yield LiveEvent(audio=AUDIO_B, output_transcript="Discard this.")
            yield LiveEvent(interrupted=True)
        yield LiveEvent(audio=AUDIO_A)
        await self.release_gate.wait()
        if self.answer is None:
            yield LiveEvent(output_transcript="Partial result")
            raise RuntimeError("Synthetic provider failure")
        yield LiveEvent(output_transcript=self.answer)
        yield LiveEvent(tool_calls=[LiveToolCall("keep_listening", "1", {})])
        yield LiveEvent(audio=AUDIO_B)
        yield LiveEvent(turn_complete=True, incomplete=self.answer == "Unfinished")

    async def send_tool_responses(self, responses):
        assert [response.name for response in responses] == ["keep_listening"]


def _assist(hass, entry, monkeypatch, streaming):
    """Use real Core stages, chat log, TTS cache and entity with local routing."""
    agent = GPTRealtimeConversationAgent(hass, entry)
    agent.entity_id = "conversation.gpt"
    engine = GPTRealtimeTTS(entry)
    engine.hass = hass
    engine._attr_name = "GPT"
    engine.async_write_ha_state = Mock()
    monkeypatch.setattr(tts, "get_engine_instance", lambda *_: engine)

    async def converse(**inputs):
        user = SimpleNamespace(**inputs)
        return await agent._async_handle_message(user, current_chat_log.get())

    monkeypatch.setattr(conversation, "async_converse", converse)
    hass.bus = Mock()
    hass.data[chat_session.DATA_CHAT_SESSION] = {}
    hass.data[chat_session.DATA_CHAT_SESSION_CLEANUP] = Mock()
    manager = tts.SpeechManager(hass, False, "", 60)
    manager.memcache_cleanup = manager.token_to_stream_cleanup = Mock()
    events = []
    host = SimpleNamespace(
        hass=hass,
        context=Context(),
        pipeline=SimpleNamespace(
            conversation_language="en",
            prefer_local_intents=False,
            tts_language="en",
            tts_voice=None,
        ),
        device_id="satellite",
        satellite_id=None,
        audio_settings=SimpleNamespace(needs_processor=False),
        process_event=events.append,
    )
    processor = _DefaultPipelineProcessor(host)
    processor.intent_agent = conversation.AgentInfo(agent.entity_id, "GPT", True)
    processor._intent_agent_only = True
    processor._conversation_data = PipelineConversationData()
    processor.tts_stream = tts.ResultStream(
        hass,
        "token",
        "wav",
        "audio/wav",
        "tts.gpt",
        False,
        "en",
        {tts.ATTR_PREFERRED_FORMAT: "wav"},
        streaming,
        manager,
    )
    return processor, events


@pytest.mark.parametrize(
    "mode,answer,streaming,interrupt,caption",
    [
        ("adaptive", ANSWER, True, False, ANSWER),
        ("adaptive", ANSWER, True, True, ANSWER),
        ("adaptive", "", True, False, None),
        ("adaptive", "Unfinished", True, False, None),
        ("adaptive", None, True, False, None),
        ("adaptive", ANSWER, False, False, None),
        ("fast", ANSWER, True, False, None),
        ("transcript", ANSWER, True, False, ANSWER),
        ("transcript", "", True, False, None),
    ],
)
@pytest.mark.parametrize("only_after_question", [False, True])
async def test_assist_response(
    monkeypatch, mode, answer, streaming, interrupt, caption, only_after_question
):
    hass = FakeHass()
    entity, sessions, turns = _make_entity(
        hass,
        {
            "api_key": "fake",
            CONF_LLM_HASS_API: [],
            CONF_GPT_RESPONSE_MODE: mode,
            CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: only_after_question,
        },
        GPTRealtimeSTT,
    )
    reply = Reply(answer, interrupt)
    client = ScriptedClient(reply)
    _bind_client(entity, client)
    monkeypatch.setattr(
        "gemini_live.stt.active_pipeline_context",
        lambda *_: ("test-turn", "satellite", None),
    )
    processor, events = _assist(hass, entity.entry, monkeypatch, streaming)
    mic = MicStream()
    mic.put(MIC_CHUNK)
    mic.close()
    try:
        async with asyncio.timeout(3):
            stt = await entity.async_process_audio_stream(_metadata(), mic.chunks())
            assert stt.text == QUESTION
            assert client.captured_config.transcribe_output is (mode != "fast")
            intent = asyncio.create_task(
                processor.recognize_intent(stt.text, "test-turn", None)
            )
            result = processor.tts_stream.async_stream_result()
            played = b""
            if streaming and (
                mode == "adaptive" or (mode == "fast" and only_after_question)
            ):
                # A real PCM sample, not just a WAV header, before any caption.
                while len(played) <= 44:
                    played += await anext(result)
                assert played[44:] == AUDIO_A
                assert not intent.done()
            reply.release_gate.set()
            speech, _ = await intent
            await processor.text_to_speech(speech)
            results = await asyncio.gather(
                *hass.background_tasks, return_exceptions=True
            )
            errors = [e for e in results if isinstance(e, BaseException)]
            assert [str(e) for e in errors] == (
                ["Synthetic provider failure"] if answer is None else []
            )
            played += b"".join([chunk async for chunk in result])
            assert played[44:] == (AUDIO_A if answer is None else AUDIO_A + AUDIO_B)
            assert len(processor.tts_stream._manager.mem_cache) == 1
            if caption is None:
                assert KEY.fullmatch(speech.rstrip())
            else:
                assert speech == caption
            assert (
                next(e.data["tts_input"] for e in events if e.type == "tts-start")
                == speech
            )
            output = next(
                e.data["intent_output"] for e in events if e.type == "intent-end"
            )
            assert output["continue_conversation"] is (
                answer is not None or not only_after_question
            )
            assert output["response"]["speech"]["plain"]["speech"] == speech
            assert hass.bus.async_fire.call_args.args[1]["assistant_text"] == speech
            log = hass.data[DATA_CHAT_LOGS]["test-turn"]
            assert [item.content for item in log.content[1:]] == [QUESTION, speech]
            assert not turns._pending
    finally:
        reply.release_gate.set()
        turns.clear()
        await sessions.async_close_all()


async def test_two_satellites_reverse_order_and_duplicate_fetch():
    """Equal caption prefixes cannot identify the correct speaker."""
    store = TurnStore()
    deltas = asyncio.Queue()
    log = SimpleNamespace(delta_listener=lambda _, delta: deltas.put_nowait(delta))
    a, b = AudioStream(), AudioStream()
    captions = [asyncio.Future(), asyncio.Future()]
    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        first = tasks.create_task(_adaptive_speech(log, store, "key-a", a, captions[0]))
        second = tasks.create_task(
            _adaptive_speech(log, store, "key-b", b, captions[1])
        )
        messages = [(await deltas.get())["content"] for _ in captions]
        assert store.take_streaming_audio("key") is None
        assert store.take_streaming_audio(messages[1]) is b
        assert store.take_streaming_audio(messages[1]) is None
        captions[1].set_result("The light is off.")
        assert await second == "The light is off."
        assert not first.done()
        assert store.take_streaming_audio(messages[0]) is a
        captions[0].set_result("The light is on.")
        assert await first == "The light is on."
    assert not store._pending


async def test_fully_buffered_answer_before_tts_task_starts():
    store = TurnStore()
    audio = AudioStream()
    caption = asyncio.Future()
    caption.set_result("Done.")
    claimed = []

    def start_later(_, delta):
        def claim():
            claimed.append(store.take_streaming_audio(delta["content"]))

        asyncio.get_running_loop().call_soon(claim)

    log = SimpleNamespace(delta_listener=start_later)
    assert await _adaptive_speech(log, store, "key", audio, caption) == "Done."
    assert claimed == [audio]


async def test_no_listener_keeps_audio_retrievable():
    store = TurnStore()
    audio = AudioStream()
    caption = asyncio.Future()
    caption.set_result("Done.")
    assert (
        await _adaptive_speech(SimpleNamespace(), store, "key", audio, caption) == "key"
    )
    assert store.take_audio("key") is audio
    assert store.take_audio("key") is None


async def test_cancel_before_tts_claim_retires_key():
    store = TurnStore()
    audio = AudioStream()
    caption = asyncio.Future()
    started = asyncio.Event()
    log = SimpleNamespace(delta_listener=lambda *_: started.set())
    task = asyncio.create_task(_adaptive_speech(log, store, "old-key", audio, caption))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.take_streaming_audio("old-key") is None
    assert store.take_audio("old-key") is None
    async with asyncio.timeout(1):
        assert [chunk async for chunk in audio.async_chunks()] == []
