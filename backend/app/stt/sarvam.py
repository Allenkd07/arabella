"""Sarvam AI speech-to-text through its REST API (POST /speech-to-text), behind the streaming session interface.

The REST API transcribes a whole recording of up to about 30 seconds per request. A session therefore buffers
the audio it is sent; whenever the buffer reaches MAX_CHUNK_SEC it cuts at the quietest moment of the last few
seconds (so a word is rarely split) and transcribes that part in the background, and end_audio() sends the
rest. Each part comes back as one final event, in order. There are no interim events, so in the live app text
appears part by part rather than word by word; Sarvam's streaming WebSocket API can replace this later.

Docs: https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
"""

import asyncio
import io
import logging
import wave
from array import array
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from app.stt.base import (
    QUOTA_MESSAGE,
    SAMPLE_RATE,
    UNAVAILABLE_MESSAGE,
    SpeechToTextError,
    SpeechToTextProvider,
    SpeechToTextSession,
    TranscriptEvent,
)

logger = logging.getLogger(__name__)

API_URL = "https://api.sarvam.ai/speech-to-text"
BYTES_PER_SEC = SAMPLE_RATE * 2  # 16-bit mono
MAX_CHUNK_SEC = 25  # under the ~30 s the REST endpoint is meant for
CUT_SEARCH_SEC = 5  # look for the quietest moment in the last seconds of a full chunk
CUT_WINDOW_SEC = 0.1
MIN_PART_SEC = 1.0  # shorter parts are padded with silence, so a short tail is not rejected as too short
REQUEST_TIMEOUT_SEC = 30.0
# 402 = out of credits, 429 = rate limit: both mean "over the limit" to a user. Bad keys (403) and server
# errors get the generic message: they are for the operator, not the user.
_QUOTA_STATUSES = {402, 429}


def quiet_cut(pcm: bytes, *, search_from: int) -> int:
    """Byte offset at the middle of the quietest CUT_WINDOW_SEC window that starts at or after search_from."""
    window = int(CUT_WINDOW_SEC * SAMPLE_RATE) * 2
    search_from -= search_from % 2
    best_offset, best_energy = len(pcm), None
    for start in range(search_from, len(pcm) - window + 1, window):
        samples = array("h", pcm[start : start + window])  # host order; little-endian on all supported hosts
        energy = sum(abs(s) for s in samples)
        if best_energy is None or energy <= best_energy:  # on a tie the later cut: longer parts, fewer requests
            best_offset, best_energy = start + window // 2, energy
    return best_offset - best_offset % 2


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


class SarvamSession(SpeechToTextSession):
    def __init__(self, client: httpx.AsyncClient, *, api_key: str, model: str, mode: str, language_code: str) -> None:
        self._client = client
        self._headers = {"api-subscription-key": api_key}
        self._form = {"model": model, "mode": mode, "language_code": language_code}
        self._buffer = bytearray()
        self._parts: asyncio.Queue[asyncio.Task[TranscriptEvent | None] | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task[TranscriptEvent | None]] = []
        self._ended = False

    @property
    def ends_when_done(self) -> bool:
        return True

    async def send_audio(self, pcm: bytes) -> None:
        if self._ended:
            return
        self._buffer.extend(pcm)
        limit = MAX_CHUNK_SEC * BYTES_PER_SEC
        while len(self._buffer) >= limit:
            # Search only the first limit bytes, so a part never exceeds MAX_CHUNK_SEC however much was sent.
            cut = quiet_cut(bytes(self._buffer[:limit]), search_from=limit - CUT_SEARCH_SEC * BYTES_PER_SEC)
            self._submit(bytes(self._buffer[:cut]))
            del self._buffer[:cut]

    async def end_audio(self) -> None:
        if self._ended:
            return
        self._ended = True
        if self._buffer:
            self._submit(bytes(self._buffer))
            self._buffer.clear()
        self._parts.put_nowait(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while (task := await self._parts.get()) is not None:
            event = await task
            if event is not None:
                yield event

    def _submit(self, pcm: bytes) -> None:
        pcm += bytes(max(0, int(MIN_PART_SEC * BYTES_PER_SEC) - len(pcm)))
        task = asyncio.create_task(self._transcribe(pcm))
        self._tasks.append(task)
        self._parts.put_nowait(task)

    async def _transcribe(self, pcm: bytes) -> TranscriptEvent | None:
        try:
            response = await self._client.post(
                API_URL,
                headers=self._headers,
                data=self._form,
                files={"file": ("audio.wav", to_wav(pcm), "audio/wav")},
            )
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError(f"unexpected response body: {response.text[:200]}")
        except (httpx.HTTPError, ValueError) as exc:  # ValueError: a body that is not a JSON object
            raise to_user_error(exc) from exc
        text = (body.get("transcript") or "").strip()
        return TranscriptEvent(type="final", text=text, language=body.get("language_code")) if text else None

    async def close(self) -> None:
        """Cancels requests still running, e.g. when the caller stops waiting."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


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

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[SarvamSession]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SEC, transport=self._transport) as client:
            session = SarvamSession(
                client, api_key=self._api_key, model=self._model, mode=self._mode, language_code=self._language_code
            )
            try:
                yield session
            finally:
                await session.close()
