"""Sarvam AI speech-to-text through its REST API (POST /speech-to-text), behind the streaming session interface.

The REST API transcribes a whole recording of up to about 30 seconds per request, so the session is a
BufferedSession sending parts of up to MAX_PART_SEC. Sarvam's streaming WebSocket API can replace this later.

Mode "auto" picks Sarvam's mode per language: codemix for Hindi and English, which writes English words in Latin
letters ("कल meeting है"), and transcribe for every other language, which keeps loanwords in that language's
script (codemix would write "office-ൽ" in Malayalam). With one language hint the mode follows the hint. With
automatic detection the first part is sent in codemix and later parts follow the language Sarvam detected in the
latest part back, so a short session in another language may keep English words in Latin letters. A session opened
with_previous_language (one per conversation turn) sends its first part in that language's mode instead.

Docs: https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
"""

import asyncio
import copy
import io
import logging
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from app.stt.base import (
    QUOTA_MESSAGE,
    SAMPLE_RATE,
    UNAVAILABLE_MESSAGE,
    SpeechToTextError,
    SpeechToTextProvider,
    TranscriptEvent,
)
from app.stt.buffered import BufferedSession

logger = logging.getLogger(__name__)

API_URL = "https://api.sarvam.ai/speech-to-text"
MAX_PART_SEC = 25  # under the ~30 s the REST endpoint is meant for
MIN_PART_SEC = 1.0  # shorter parts are padded with silence, so a short tail is not rejected as too short
REQUEST_TIMEOUT_SEC = 30.0
# 402 = out of credits, 429 = rate limit: both mean "over the limit" to a user. Bad keys (403) and server
# errors get the generic message: they are for the operator, not the user.
_QUOTA_STATUSES = {402, 429}
AUTO_MODE = "auto"
CODEMIX_LANGUAGES = frozenset({"hi", "en"})


def mode_for(language_code: str) -> str:
    """Sarvam mode for a language code (hi-IN, ml, …); "unknown" (not detected yet) gets codemix."""
    language = language_code.lower().split("-")[0]
    return "codemix" if language == "unknown" or language in CODEMIX_LANGUAGES else "transcribe"


def to_wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def to_user_error(exc: Exception) -> SpeechToTextError:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        logger.warning("Sarvam speech-to-text error %s: %s", status, exc.response.text[:500])
        return SpeechToTextError(QUOTA_MESSAGE if status in _QUOTA_STATUSES else UNAVAILABLE_MESSAGE)
    logger.warning("Sarvam speech-to-text request failed: %r", exc)
    return SpeechToTextError(UNAVAILABLE_MESSAGE)


class SarvamSession(BufferedSession):
    def __init__(
        self, client: httpx.AsyncClient, *, api_key: str, model: str, mode: str, language_code: str,
        previous_language: str | None = None,
    ) -> None:
        super().__init__(max_part_sec=MAX_PART_SEC, min_part_sec=MIN_PART_SEC)
        self._client = client
        self._headers = {"api-subscription-key": api_key}
        self._form = {"model": model, "language_code": language_code}
        self._mode = mode.lower()
        self._detects = self._mode == AUTO_MODE and language_code == "unknown"
        # The hint, or the language detected in the latest part back (before any: the speaker's previous one).
        self._language = previous_language if self._detects and previous_language else language_code
        self._parts_started = 0
        self._first_part_back = asyncio.Event()

    async def transcribe_part(self, pcm: bytes) -> TranscriptEvent | None:
        first = self._parts_started == 0
        self._parts_started += 1
        try:
            if self._detects and not first:
                # Live audio reaches a second part long after the first is back; audio sent all at once waits.
                await self._first_part_back.wait()
            return await self._transcribe(pcm)
        finally:
            if first:
                self._first_part_back.set()

    async def _transcribe(self, pcm: bytes) -> TranscriptEvent | None:
        mode = mode_for(self._language) if self._mode == AUTO_MODE else self._mode
        try:
            response = await self._client.post(
                API_URL,
                headers=self._headers,
                data={**self._form, "mode": mode},
                files={"file": ("audio.wav", to_wav(pcm), "audio/wav")},
            )
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError(f"unexpected response body: {response.text[:200]}")
        except (httpx.HTTPError, ValueError) as exc:  # ValueError: a body that is not a JSON object
            raise to_user_error(exc) from exc
        text = (body.get("transcript") or "").strip()
        language = body.get("language_code")
        if self._detects and text and isinstance(language, str) and language:
            self._language = language
        return TranscriptEvent(type="final", text=text, language=language) if text else None


class SarvamProvider(SpeechToTextProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        mode: str,
        language_codes: list[str],
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass a fake server
    ) -> None:
        if not api_key:
            raise RuntimeError("SARVAM_API_KEY is not set")
        self._api_key = api_key
        self._model = model
        self._mode = mode
        self._transport = transport
        # Sarvam takes one language or "unknown" (automatic detection, which also handles code-switching).
        self._language_code = language_codes[0] if len(language_codes) == 1 else "unknown"
        self._previous_language: str | None = None

    def with_previous_language(self, language: str) -> "SarvamProvider":
        provider = copy.copy(self)
        provider._previous_language = language
        return provider

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[SarvamSession]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC, transport=self._transport) as client:
            session = SarvamSession(
                client, api_key=self._api_key, model=self._model, mode=self._mode, language_code=self._language_code,
                previous_language=self._previous_language,
            )
            try:
                yield session
            finally:
                await session.close()
