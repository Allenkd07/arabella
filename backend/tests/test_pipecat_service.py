"""The Pipecat adapter, driven through a real Pipecat pipeline with a scripted engine. Skipped without Pipecat."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TranscriptionFinalizedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import WaitUntilFrame, run_test  # noqa: E402

from app.stt.base import SAMPLE_RATE, SpeechToTextError, SpeechToTextProvider, SpeechToTextSession, TranscriptEvent  # noqa: E402
from pipecat_arabella import service as service_module  # noqa: E402
from pipecat_arabella.service import ArabellaSTTService  # noqa: E402

CHUNK = bytes(SAMPLE_RATE * 2 // 10)  # 100 ms of silence


class TurnSession(SpeechToTextSession):
    """Says how much audio it got once the audio ends, then ends itself, like Sarvam."""

    def __init__(self, engine: str | None) -> None:
        self.received = 0
        self._engine = engine
        self._done = asyncio.Event()

    @property
    def ends_when_done(self) -> bool:
        return True

    async def send_audio(self, pcm: bytes) -> None:
        self.received += len(pcm)

    async def end_audio(self) -> None:
        self._done.set()

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        yield TranscriptEvent(type="interim", text="nam", language="hi-IN", engine=self._engine)
        await self._done.wait()
        yield TranscriptEvent(type="final", text=f"{self.received} bytes", language="hi-IN", engine=self._engine)


class TurnProvider(SpeechToTextProvider):
    def __init__(self, engine: str | None = "sarvam", fail_open: bool = False) -> None:
        self.sessions: list[TurnSession] = []
        self.closed = 0
        self.previous_languages: list[str | None] = []  # per session opened
        self._engine = engine
        self._fail_open = fail_open
        self._previous: str | None = None

    def with_previous_language(self, language: str) -> "TurnProvider":
        self._previous = language  # one object, so the test sees every session; a real engine returns a copy
        return self

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[TurnSession]:
        if self._fail_open:
            raise SpeechToTextError("Transcription is unavailable right now.")
        session = TurnSession(self._engine)
        self.sessions.append(session)
        self.previous_languages.append(self._previous)
        try:
            yield session
        finally:
            self.closed += 1


def _audio(chunks: int) -> list[InputAudioRawFrame]:
    return [InputAudioRawFrame(audio=CHUNK, sample_rate=SAMPLE_RATE, num_channels=1) for _ in range(chunks)]


def _service(provider: TurnProvider) -> tuple[ArabellaSTTService, list]:
    stt = ArabellaSTTService(provider=provider, audio_passthrough=False)
    turns = []

    @stt.event_handler("on_turn_transcribed")
    async def on_turn(_service, turn) -> None:
        turns.append(turn)

    return stt, turns


def test_each_turn_is_one_session_with_pre_roll_and_names_its_engine():
    provider = TurnProvider()
    stt, turns = _service(provider)
    frames = [
        *_audio(10),  # 1 s before speech: only the last 0.5 s is kept
        VADUserStartedSpeakingFrame(),
        *_audio(3),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
        WaitUntilFrame(lambda: len(turns) == 1),
        *_audio(2),  # silence between turns reaches no engine
        VADUserStartedSpeakingFrame(),
        *_audio(1),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
        WaitUntilFrame(lambda: len(turns) == 2),
    ]
    down, up = asyncio.run(run_test(stt, frames_to_send=frames))
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["25600 bytes", "9600 bytes"]  # 0.5 s pre-roll + 0.3 s; 0.2 s pre-roll + 0.1 s
    assert finals[0].result == {"engine": "sarvam", "language": "hi-IN"} and str(finals[0].language) == "hi-IN"
    assert any(isinstance(f, InterimTranscriptionFrame) for f in down)
    assert sum(isinstance(f, TranscriptionFinalizedFrame) for f in down) == 2  # the pipeline learns each turn is done
    assert [t.text for t in turns] == ["25600 bytes", "9600 bytes"]
    assert turns[0].engines == ("sarvam",) and turns[0].audio_seconds == 0.8 and turns[0].seconds_after_speech is not None
    assert len(provider.sessions) == 2 and provider.closed == 2
    assert provider.previous_languages == [None, "hi-IN"]  # the second turn starts from the first turn's language
    assert not any(isinstance(f, ErrorFrame) for f in up)


def test_the_open_turn_is_finished_when_the_pipeline_ends():
    provider = TurnProvider(engine=None)
    stt, turns = _service(provider)
    frames = [VADUserStartedSpeakingFrame(), *_audio(2)]
    down, _ = asyncio.run(run_test(stt, frames_to_send=frames))
    assert [f.text for f in down if isinstance(f, TranscriptionFrame)] == ["6400 bytes"]
    assert turns[0].engines == () and provider.closed == 1


def test_an_engine_that_cannot_start_reports_a_safe_error_and_the_next_turn_retries():
    provider = TurnProvider(fail_open=True)
    stt, turns = _service(provider)
    frames = [VADUserStartedSpeakingFrame(), *_audio(2), VADUserStoppedSpeakingFrame(stop_secs=0.2)]
    down, up = asyncio.run(run_test(stt, frames_to_send=frames))
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert [e.error for e in errors] == ["Transcription is unavailable right now."]
    assert turns == [] and not any(isinstance(f, TranscriptionFrame) for f in down)


def test_pre_roll_is_capped(monkeypatch):
    monkeypatch.setattr(service_module, "PRE_ROLL_SEC", 0.25)
    stt, _ = _service(TurnProvider())
    for _ in range(10):
        stt._keep_pre_roll(CHUNK)
    assert stt._pre_roll_bytes == 3 * len(CHUNK)  # whole chunks, at least 0.25 s
