"""Speech-to-text provider interface (Strategy). The WebSocket route depends only on these types."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Literal

# Audio contract between browser and providers: 16-bit little-endian PCM, mono, 16 kHz.
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class TranscriptEvent:
    # "interim" text may still change; "final" text is a finished speech segment.
    type: Literal["interim", "final"]
    text: str
    language: str | None = None  # BCP-47 code detected by the provider, if it reports one
    engine: str | None = None  # engine that produced it, set when STT_PROVIDER=router


class SpeechToTextError(Exception):
    """Provider failure carrying a message that is safe to show users; details belong in the logs."""


# User-safe messages shared by the engines.
QUOTA_MESSAGE = "Arabella has reached its transcription limit for now. Please try again later."
UNAVAILABLE_MESSAGE = "Transcription is unavailable right now. Please try again in a moment."


class SpeechToTextSession(ABC):
    @abstractmethod
    async def send_audio(self, pcm: bytes) -> None: ...

    @abstractmethod
    async def end_audio(self) -> None:
        """No more audio will be sent; pending events are still emitted."""

    @abstractmethod
    def events(self) -> AsyncIterator[TranscriptEvent]:
        """Yield transcript events until the session is finished."""

    @property
    def ends_when_done(self) -> bool:
        """True if events() ends by itself after end_audio(), once the text of all sent audio is out. Callers
        then wait for that, up to their hard timeout, instead of taking a quiet spell as the end. Streaming
        engines that keep the session open, like Gemini Live, leave it False."""
        return False


class SpeechToTextProvider(ABC):
    @abstractmethod
    def open_session(self) -> AbstractAsyncContextManager[SpeechToTextSession]: ...

    def with_previous_language(self, language: str) -> "SpeechToTextProvider":
        """This provider for a new session of a speaker last heard in language (a code the engine detected, e.g.
        ml-IN), as when each turn of a conversation is its own session. A soft hint: an engine may let it shape its
        first guess (Sarvam's auto mode picks the first part's mode from it) but still detects the language, since
        the speaker may switch. Default: the provider unchanged."""
        return self
