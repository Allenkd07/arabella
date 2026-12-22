import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from app.core.config import get_settings
from app.stt.base import SpeechToTextError, SpeechToTextProvider, SpeechToTextSession, TranscriptEvent
from app.stt.factory import build_engine, engine_label
from app.stt.router import FallbackProvider, parse_routes, route_key


class ScriptedSession(SpeechToTextSession):
    """Echoes the audio it got as one final event after end_audio, or fails at a chosen point."""

    def __init__(self, fail_on: str | None, text_first: bool) -> None:
        self.audio = bytearray()
        self.fail_on = fail_on
        self.text_first = text_first
        self._ended = asyncio.Event()

    async def send_audio(self, pcm: bytes) -> None:
        if self.fail_on == "send":
            raise SpeechToTextError("send failed")
        self.audio.extend(pcm)

    async def end_audio(self) -> None:
        self._ended.set()

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        if self.text_first:
            yield TranscriptEvent(type="interim", text="early")
        if self.fail_on == "events":
            raise SpeechToTextError("events failed")
        await self._ended.wait()
        yield TranscriptEvent(type="final", text=self.audio.decode())


class ScriptedProvider(SpeechToTextProvider):
    def __init__(self, fail_on: str | None = None, text_first: bool = False) -> None:
        self.fail_on = fail_on
        self.text_first = text_first
        self.sessions: list[ScriptedSession] = []
        self.closed = 0

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[ScriptedSession]:
        if self.fail_on == "open":
            raise SpeechToTextError("open failed")
        session = ScriptedSession(self.fail_on, self.text_first)
        self.sessions.append(session)
        try:
            yield session
        finally:
            self.closed += 1


async def _transcribe(provider: SpeechToTextProvider, chunks: list[bytes]) -> list[TranscriptEvent]:
    async with provider.open_session() as session:
        collected: list[TranscriptEvent] = []

        async def consume() -> None:
            async for event in session.events():
                collected.append(event)

        consumer = asyncio.create_task(consume())
        await asyncio.sleep(0)  # the consumer is waiting on the first engine before any audio is sent
        for chunk in chunks:
            await session.send_audio(chunk)
            await asyncio.sleep(0)
        await session.end_audio()
        await asyncio.wait_for(consumer, 2)
    return collected


def test_parse_routes():
    assert parse_routes(" hi = sarvam > gemini , ML=sarvam, *=gemini ") == {
        "hi": ["sarvam", "gemini"], "ml": ["sarvam"], "*": ["gemini"]
    }
    for bad in ("hi=sarvam", "*=sarvam,*=gemini", "*=sarvam>sarvam", "*=openai", "*=", "sarvam", "*=sarvam>>gemini"):
        with pytest.raises(ValueError):
            parse_routes(bad)


def test_parse_routes_with_any_names_keeps_their_case():
    assert parse_routes("hi=Run-A>run_b,*=run.c", names=None) == {"hi": ["Run-A", "run_b"], "*": ["run.c"]}


def test_the_previous_language_reaches_every_engine_through_router_and_clean_up():
    from app.stt.postprocessed import PostProcessedProvider

    seen = []

    class Remembers(ScriptedProvider):
        def with_previous_language(self, language):
            seen.append(language)
            return self

    wrapped = PostProcessedProvider(FallbackProvider([("sarvam", Remembers()), ("gemini", Remembers())]), str.upper)
    assert isinstance(wrapped.with_previous_language("ml-IN"), PostProcessedProvider)
    assert seen == ["ml-IN", "ml-IN"]
    assert ScriptedProvider().with_previous_language("ml-IN") is not None  # engines without a use keep the default


def test_route_key():
    routes = parse_routes("hi=sarvam,*=gemini")
    assert route_key(["hi-IN"], routes) == "hi"
    assert route_key(["ml-IN"], routes) == "*"  # no route of its own
    assert route_key([], routes) == "*"  # automatic detection
    assert route_key(["hi-IN", "en-IN"], routes) == "*"


def test_first_engine_answers_and_events_name_it():
    first, second = ScriptedProvider(), ScriptedProvider()
    events = asyncio.run(_transcribe(FallbackProvider([("sarvam", first), ("gemini", second)]), [b"ab", b"cd"]))
    assert [(e.text, e.engine) for e in events] == [("abcd", "sarvam")]
    assert not second.sessions


@pytest.mark.parametrize("fail_on", ["open", "send", "events"])
def test_falls_back_and_replays_audio_when_the_first_engine_fails_before_any_text(fail_on):
    first, second = ScriptedProvider(fail_on=fail_on), ScriptedProvider()
    events = asyncio.run(_transcribe(FallbackProvider([("sarvam", first), ("gemini", second)]), [b"ab", b"cd"]))
    assert [(e.text, e.engine) for e in events] == [("abcd", "gemini")]
    assert first.closed == len(first.sessions)  # a failed session is closed, not leaked
    assert second.closed == 1


def test_no_fallback_once_text_was_sent():
    first, second = ScriptedProvider(fail_on="events", text_first=True), ScriptedProvider()
    with pytest.raises(SpeechToTextError, match="events failed"):
        asyncio.run(_transcribe(FallbackProvider([("sarvam", first), ("gemini", second)]), [b"ab"]))
    assert not second.sessions


def test_last_engine_failure_reaches_the_caller():
    provider = FallbackProvider([("sarvam", ScriptedProvider(fail_on="open")), ("gemini", ScriptedProvider(fail_on="send"))])
    with pytest.raises(SpeechToTextError, match="send failed"):
        asyncio.run(_transcribe(provider, [b"ab"]))


def test_no_fallback_past_the_replay_cap(monkeypatch):
    monkeypatch.setattr("app.stt.router.MAX_REPLAY_SEC", 0)
    first, second = ScriptedProvider(fail_on="send"), ScriptedProvider()
    with pytest.raises(SpeechToTextError, match="send failed"):
        asyncio.run(_transcribe(FallbackProvider([("sarvam", first), ("gemini", second)]), [b"ab"]))


@pytest.fixture
def router_settings(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "router")
    monkeypatch.setenv("STT_ROUTES", "hi=sarvam>gemini,*=gemini")
    monkeypatch.setenv("SARVAM_API_KEY", "k")
    monkeypatch.setenv("STT_LANGUAGES", "")
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_build_engine_picks_the_route_for_the_language_hint(router_settings):
    assert [name for name, _ in build_engine(["hi-IN"]).chain] == ["sarvam", "gemini"]
    assert [name for name, _ in build_engine(["ml-IN"]).chain] == ["gemini"]
    assert [name for name, _ in build_engine([]).chain] == ["gemini"]


def test_router_label_changes_with_any_engine_setting(router_settings):
    label = engine_label()
    assert label.startswith("router-hi-sarvam-gemini_other-gemini-")
    router_settings.setenv("SARVAM_MODE", "codemix")
    get_settings.cache_clear()
    assert engine_label() != label


def test_after_every_engine_failed_both_sides_get_the_user_safe_error():
    async def scenario() -> None:
        provider = FallbackProvider([("sarvam", ScriptedProvider(fail_on="open")), ("gemini", ScriptedProvider(fail_on="send"))])
        async with provider.open_session() as session:
            with pytest.raises(SpeechToTextError, match="send failed"):
                await session.send_audio(b"ab")
            with pytest.raises(SpeechToTextError, match="send failed"):  # not RuntimeError, not a hang
                async for _ in session.events():
                    pass
            with pytest.raises(SpeechToTextError, match="send failed"):
                await session.send_audio(b"cd")

    asyncio.run(scenario())


def test_cancelled_events_of_a_replaced_engine_do_not_end_the_session():
    class CancelledOnCloseSession(ScriptedSession):
        """Like a buffered engine: closing it cancels the part its events() waits on."""

        def __init__(self) -> None:
            super().__init__(fail_on="send", text_first=False)
            self.waiting: asyncio.Future = asyncio.get_running_loop().create_future()

        async def events(self) -> AsyncIterator[TranscriptEvent]:
            await self.waiting
            yield TranscriptEvent(type="final", text="never")

    class CancelledOnCloseProvider(ScriptedProvider):
        @asynccontextmanager
        async def open_session(self) -> AsyncIterator[CancelledOnCloseSession]:
            session = CancelledOnCloseSession()
            try:
                yield session
            finally:
                session.waiting.cancel()

    async def scenario() -> list[TranscriptEvent]:
        provider = FallbackProvider([("sarvam", CancelledOnCloseProvider()), ("gemini", ScriptedProvider())])
        return await _transcribe(provider, [b"ab", b"cd"])

    assert [(e.text, e.engine) for e in asyncio.run(scenario())] == [("abcd", "gemini")]
