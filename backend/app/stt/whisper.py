"""Local Whisper (faster-whisper, CTranslate2) behind the streaming session interface: no API key, no cost.

Whisper transcribes whole recordings, so the session is a BufferedSession sending parts of up to MAX_PART_SEC
(Whisper's own window). Parts run one at a time in a worker thread, since the model is CPU-bound. Whisper's
voice activity filter skips silence, which also stops it inventing text for silent stretches.

Optional dependency: pip install -r requirements-whisper.txt. The model downloads from Hugging Face on first use
(large-v3-turbo is about 1.6 GB) into the Hugging Face cache.
"""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.stt.base import UNAVAILABLE_MESSAGE, SpeechToTextError, SpeechToTextProvider, TranscriptEvent
from app.stt.buffered import BufferedSession

logger = logging.getLogger(__name__)

MAX_PART_SEC = 30
BEAM_SIZE = 5


class WhisperSession(BufferedSession):
    def __init__(self, provider: "WhisperProvider") -> None:
        super().__init__(max_part_sec=MAX_PART_SEC)
        self._provider = provider

    async def transcribe_part(self, pcm: bytes) -> TranscriptEvent | None:
        try:
            text, language = await asyncio.to_thread(self._provider.transcribe_pcm, pcm)
        except Exception as exc:
            logger.exception("Whisper transcription failed")
            raise SpeechToTextError(UNAVAILABLE_MESSAGE) from exc
        return TranscriptEvent(type="final", text=text, language=language) if text else None


class WhisperProvider(SpeechToTextProvider):
    def __init__(self, *, model: str, device: str, compute_type: str, language_codes: list[str], whisper_model=None) -> None:
        """whisper_model: an object with faster-whisper's transcribe(), for tests; otherwise model is loaded."""
        if whisper_model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError("faster-whisper is not installed: pip install -r requirements-whisper.txt") from exc
            whisper_model = WhisperModel(model, device=device, compute_type=compute_type)
        self._model = whisper_model
        self._lock = threading.Lock()  # one part at a time: the model already uses every core
        # Whisper takes one language ("hi", from "hi-IN") or detects it per part.
        self._language = language_codes[0].split("-")[0].lower() if len(language_codes) == 1 else None

    def transcribe_pcm(self, pcm: bytes) -> tuple[str, str | None]:
        """Blocking; runs in a worker thread. Returns the text and the language Whisper used."""
        import numpy as np  # installed with faster-whisper

        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            segments, info = self._model.transcribe(
                audio,
                language=self._language,
                beam_size=BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,  # keeps one bad segment from repeating into the next
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()  # segments decode lazily
        return text, info.language

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[WhisperSession]:
        session = WhisperSession(self)
        try:
            yield session
        finally:
            await session.close()
