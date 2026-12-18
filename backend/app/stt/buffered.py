"""Base for engines that transcribe whole recordings (Sarvam REST, local Whisper) behind the streaming interface.

A session buffers the audio it is sent. Whenever the buffer reaches max_part_sec it cuts at the quietest moment
of the last few seconds (so a word is rarely split) and transcribes that part in the background; end_audio()
sends the rest. Each part comes back as one final event, in order, and events() ends after the last one, so
callers wait for it (ends_when_done) rather than guessing the end from a quiet spell. There are no interim
events: in the live app text appears part by part.
"""

import asyncio
from abc import abstractmethod
from array import array
from collections.abc import AsyncIterator

from app.stt.base import SAMPLE_RATE, SpeechToTextSession, TranscriptEvent

BYTES_PER_SEC = SAMPLE_RATE * 2  # 16-bit mono
CUT_SEARCH_SEC = 5  # look for the quietest moment in the last seconds of a full part
CUT_WINDOW_SEC = 0.1


def quiet_cut(pcm: bytes, *, search_from: int) -> int:
    """Byte offset at the middle of the quietest CUT_WINDOW_SEC window that starts at or after search_from."""
    window = int(CUT_WINDOW_SEC * SAMPLE_RATE) * 2
    search_from = max(0, search_from - search_from % 2)
    best_offset, best_energy = len(pcm), None
    for start in range(search_from, len(pcm) - window + 1, window):
        samples = array("h", pcm[start : start + window])  # host order; little-endian on all supported hosts
        energy = sum(abs(s) for s in samples)
        if best_energy is None or energy <= best_energy:  # on a tie the later cut: longer parts, fewer requests
            best_offset, best_energy = start + window // 2, energy
    return best_offset - best_offset % 2


class BufferedSession(SpeechToTextSession):
    def __init__(self, *, max_part_sec: float, min_part_sec: float = 0.0) -> None:
        self._max_part_bytes = int(max_part_sec * SAMPLE_RATE) * 2
        self._min_part_bytes = int(min_part_sec * SAMPLE_RATE) * 2  # shorter parts are padded with silence
        self._buffer = bytearray()
        self._parts: asyncio.Queue[asyncio.Task[TranscriptEvent | None] | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task[TranscriptEvent | None]] = []
        self._ended = False

    @abstractmethod
    async def transcribe_part(self, pcm: bytes) -> TranscriptEvent | None:
        """Transcribes one part; None if it holds no speech. Raises SpeechToTextError with a user-safe message."""

    @property
    def ends_when_done(self) -> bool:
        return True

    async def send_audio(self, pcm: bytes) -> None:
        if self._ended:
            return
        self._buffer.extend(pcm)
        limit = self._max_part_bytes
        while len(self._buffer) >= limit:
            # Search only the first limit bytes, so a part never exceeds max_part_sec however much was sent.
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

    async def close(self) -> None:
        """Cancels parts still being transcribed, e.g. when the caller stops waiting."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _submit(self, pcm: bytes) -> None:
        pcm += bytes(max(0, self._min_part_bytes - len(pcm)))
        task = asyncio.create_task(self.transcribe_part(pcm))
        self._tasks.append(task)
        self._parts.put_nowait(task)
