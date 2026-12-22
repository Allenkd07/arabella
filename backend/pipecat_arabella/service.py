"""Arabella's speech-to-text step as a Pipecat service: the configured engine or router, plus clean-up, behind
Pipecat's STTService, so a Pipecat voice agent gets per-language routing, fallback and one output format.

Needs voice activity detection upstream (VADProcessor, or a transport with a vad_analyzer): each user turn is one
Arabella session, opened when the user starts speaking and ended when they stop, so silence between turns never
reaches a paid engine. The last PRE_ROLL_SEC of audio before speech is detected is sent first, so the start of the
first word is not cut. After a turn ends the engine's remaining text is awaited as in the live route (app/stt/settle.py)
while the next turn may already start in a new session. Each session is opened with the language last detected in the
conversation as a soft hint (SpeechToTextProvider.with_previous_language), so a Malayalam speaker's later turns are
not transcribed as if each were the first words of a new conversation.

Transcripts carry {"engine": ..., "language": ...} in their result; after each turn the "on_turn_transcribed" event
handler gets a TurnResult with the engine, the text and how long after the end of speech the last text arrived.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from app.stt.base import SAMPLE_RATE, SpeechToTextError, SpeechToTextProvider, SpeechToTextSession
from app.stt.settle import Progress, settle

logger = logging.getLogger(__name__)

PRE_ROLL_SEC = 0.5
GENERIC_ERROR_MESSAGE = "Something went wrong during transcription."
# End of speech to final text, for Pipecat's turn timing: ~1 s with Sarvam in the demo (2026-12-22); Gemini is slower.
TTFS_P99_SEC = 2.0


@dataclass(frozen=True)
class TurnResult:
    text: str  # the turn's final segments, joined
    engines: tuple[str, ...]  # engines that produced its text, as the router names them; empty for a single engine
    language: str | None  # last language the engine reported
    audio_seconds: float  # audio sent to the engine, pre-roll included
    seconds_after_speech: float | None  # from the end of speech to the last final text; None without text


@dataclass
class _Turn:
    stack: AsyncExitStack
    session: SpeechToTextSession
    progress: Progress = field(default_factory=Progress)
    forwarder: asyncio.Task | None = None
    audio_bytes: int = 0
    speech_ended_at: float | None = None  # wall clock, as VAD frames carry it
    last_final_at: float | None = None
    finals: list[str] = field(default_factory=list)
    engines: list[str] = field(default_factory=list)
    language: str | None = None


class ArabellaSTTService(STTService):
    def __init__(self, *, provider: SpeechToTextProvider | None = None, **kwargs) -> None:
        """provider: an Arabella engine; default the one the live app uses (STT_PROVIDER, STT_ROUTES and the
        TRANSCRIPT_* clean-up from backend/.env), built now so a missing key fails at startup."""
        kwargs.setdefault("settings", STTSettings(model=None, language=None))  # chosen by Arabella's own settings
        kwargs.setdefault("ttfs_p99_latency", TTFS_P99_SEC)
        super().__init__(**kwargs)
        if provider is None:
            from app.stt.factory import get_stt_provider

            provider = get_stt_provider()
        self._provider = provider
        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_bytes = 0
        self._turn: _Turn | None = None
        self._last_language: str | None = None  # last language an engine detected in this conversation
        self._last_ended: _Turn | None = None  # the turn whose end the pipeline is waiting to see finalized
        self._closing: set[asyncio.Task] = set()
        self._register_event_handler("on_turn_transcribed")

    @property
    def send_sample_rate(self) -> int:
        return SAMPLE_RATE  # Arabella's audio contract; the base class resamples other input rates

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self._start_turn()
        await super().process_frame(frame, direction)  # resets finalize state on start, sends audio to run_stt
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._end_turn(frame.timestamp - frame.stop_secs)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._turn is None:
            self._keep_pre_roll(audio)
        else:
            await self._send(self._turn, audio)
        yield None

    async def stop(self, frame: EndFrame) -> None:
        """Graceful end: the open turn is finished and its text pushed before the pipeline ends."""
        await self._end_turn(time.time())
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        await self._abort()
        await super().cancel(frame)

    async def cleanup(self) -> None:
        await self._abort()
        await super().cleanup()

    def _keep_pre_roll(self, audio: bytes) -> None:
        self._pre_roll.append(audio)
        self._pre_roll_bytes += len(audio)
        while self._pre_roll and self._pre_roll_bytes - len(self._pre_roll[0]) >= PRE_ROLL_SEC * SAMPLE_RATE * 2:
            self._pre_roll_bytes -= len(self._pre_roll.popleft())

    async def _start_turn(self) -> None:
        if self._turn is not None:  # two starts without a stop: finish the open turn first
            await self._end_turn(time.time())
        stack = AsyncExitStack()
        try:
            provider = self._provider.with_previous_language(self._last_language) if self._last_language else self._provider
            session = await stack.enter_async_context(provider.open_session())
        except Exception as exc:
            await self._report(exc)
            await stack.aclose()
            return  # this turn is lost; the next start tries again
        turn = _Turn(stack=stack, session=session)
        turn.forwarder = self.create_task(self._forward(turn), name="arabella_stt_forward")
        self._turn = turn
        pre_roll, self._pre_roll, self._pre_roll_bytes = b"".join(self._pre_roll), deque(), 0
        if pre_roll:
            await self._send(turn, pre_roll)

    async def _send(self, turn: _Turn, audio: bytes) -> None:
        try:
            await turn.session.send_audio(audio)
            turn.audio_bytes += len(audio)
        except Exception as exc:
            await self._report(exc)
            if self._turn is turn:
                self._turn = None
            self._close_in_background(turn, graceful=False)

    async def _forward(self, turn: _Turn) -> None:
        async for event in turn.session.events():
            turn.progress.note(event)
            if not event.text:
                continue
            language = _language(event.language)
            result = {"engine": event.engine, "language": event.language}
            if event.engine and event.engine not in turn.engines:
                turn.engines.append(event.engine)
            turn.language = event.language or turn.language
            if event.language and event.language.lower() != "unknown":
                self._last_language = event.language
            if event.type == "final":
                turn.finals.append(event.text)
                turn.last_final_at = time.time()
                await self.emit_stt_usage_metrics()
                await self.push_frame(TranscriptionFrame(event.text, self._user_id, time_now_iso8601(), language, result=result))
            else:
                await self.push_frame(
                    InterimTranscriptionFrame(event.text, self._user_id, time_now_iso8601(), language, result=result)
                )

    async def _end_turn(self, speech_ended_at: float) -> None:
        turn = self._turn
        if turn is None:
            return
        self._turn = None
        turn.speech_ended_at = speech_ended_at
        self._last_ended = turn
        self.request_finalize()
        self._close_in_background(turn, graceful=True)

    def _close_in_background(self, turn: _Turn, *, graceful: bool) -> None:
        task = self.create_task(self._close(turn, graceful), name="arabella_stt_close")
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def _close(self, turn: _Turn, graceful: bool) -> None:
        """Waits for the turn's remaining text (graceful) and closes its session."""
        try:
            if graceful:
                await turn.session.end_audio()
                await settle(turn.forwarder, turn.progress, turn.session)
        except Exception as exc:
            await self._report(exc)
        finally:
            await self._dispose(turn)
        if not graceful:
            return
        if self._last_ended is turn:  # a later turn has not taken over the pipeline's wait
            self.confirm_finalize()
            await self._push_transcription_finalized()
        seconds = None
        if turn.last_final_at is not None and turn.speech_ended_at is not None:
            seconds = round(max(0.0, turn.last_final_at - turn.speech_ended_at), 2)
        result = TurnResult(
            text=" ".join(turn.finals),
            engines=tuple(turn.engines),
            language=turn.language,
            audio_seconds=round(turn.audio_bytes / (SAMPLE_RATE * 2), 2),
            seconds_after_speech=seconds,
        )
        await self._call_event_handler("on_turn_transcribed", result)

    async def _dispose(self, turn: _Turn) -> None:
        if turn.forwarder is not None and not turn.forwarder.done():
            await self.cancel_task(turn.forwarder)
        elif turn.forwarder is not None and not turn.forwarder.cancelled() and turn.forwarder.exception():
            # Already reported (settle re-raised it, or sending audio failed first); collected so it isn't logged
            # again as never retrieved.
            logger.debug("Speech-to-text session ended with %r", turn.forwarder.exception())
        try:
            await turn.stack.aclose()
        except Exception:
            logger.exception("Error closing the speech-to-text session")

    async def _abort(self) -> None:
        if self._turn is not None:
            turn, self._turn = self._turn, None
            await self._dispose(turn)
        for task in list(self._closing):
            await self.cancel_task(task)
        self._closing.clear()

    async def _report(self, exc: Exception) -> None:
        if isinstance(exc, SpeechToTextError):
            await self.push_error(error_msg=str(exc), exception=exc)
        else:
            # Raw exception text can leak internals: details go to the log only.
            logger.exception("Speech-to-text failed", exc_info=exc)
            await self.push_error(error_msg=GENERIC_ERROR_MESSAGE, exception=exc)


def _language(code: str | None) -> Language | None:
    try:
        return Language(code) if code else None
    except ValueError:
        return None
