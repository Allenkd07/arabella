"""Decorator that applies a text clean-up to every event of another provider, so routes stay engine-agnostic."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace

from app.stt.base import SpeechToTextProvider, SpeechToTextSession, TranscriptEvent

logger = logging.getLogger(__name__)


class PostProcessedSession(SpeechToTextSession):
    def __init__(self, inner: SpeechToTextSession, transform: Callable[[str], str]) -> None:
        self._inner = inner
        self._transform = transform

    async def send_audio(self, pcm: bytes) -> None:
        await self._inner.send_audio(pcm)

    async def end_audio(self) -> None:
        await self._inner.end_audio()

    @property
    def ends_when_done(self) -> bool:
        return self._inner.ends_when_done

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        # Interims are transformed too, so text does not change script when it becomes final.
        async for event in self._inner.events():
            yield replace(event, text=self._safe_transform(event.text))

    def _safe_transform(self, text: str) -> str:
        # Clean-up must never cost the user their transcript: on any failure, pass the engine's text through.
        try:
            return self._transform(text)
        except Exception:
            logger.exception("Transcript clean-up failed; sending the text unchanged")
            return text


class PostProcessedProvider(SpeechToTextProvider):
    def __init__(self, inner: SpeechToTextProvider, transform: Callable[[str], str]) -> None:
        self._inner = inner
        self._transform = transform

    def with_previous_language(self, language: str) -> "PostProcessedProvider":
        return PostProcessedProvider(self._inner.with_previous_language(language), self._transform)

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[PostProcessedSession]:
        async with self._inner.open_session() as session:
            yield PostProcessedSession(session, self._transform)
