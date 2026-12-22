"""Streams each clip through a speech-to-text provider and caches the transcript.

The cache is keyed by run label, clip id and audio hash, so a clip reaches the provider only once:
re-scoring, and later post-processing experiments, cost no quota.
"""

import asyncio
import contextlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from app.stt.base import SAMPLE_RATE, SpeechToTextError, SpeechToTextProvider, TranscriptEvent
from evaluation.dataset import DATA_DIR, EVAL_DIR, Clip, audio_hash, read_pcm

RESULTS_DIR = EVAL_DIR / "results"

CHUNK_MS = 100  # same chunk size the browser worklet sends
CHUNK_BYTES = SAMPLE_RATE * 2 * CHUNK_MS // 1000
SETTLE_SEC = 1.5  # after the last final, as in the live route
PENDING_IDLE_SEC = 3.0  # an interim is still open
FLUSH_TIMEOUT_SEC = 10.0
# An engine that ends the session itself (Sarvam, Whisper) may still be working through the clip's parts when
# it ends, e.g. local Whisper in --fast mode. Offline nobody is waiting, so it gets the clip's length plus this.
FINISH_GRACE_SEC = 60.0
# A clip that fails (e.g. a local model stuck on one recording) is skipped and the run goes on; this many
# failures in a row stop it, since then the engine itself is likely down (no key, no quota, no network).
MAX_FAILURES_IN_A_ROW = 2


@dataclass(frozen=True)
class Segment:
    text: str
    language: str | None
    engine: str | None = None  # set by the router; None for a single engine and in older transcripts


@dataclass(frozen=True)
class Transcript:
    clip_id: str
    audio_sha256: str
    label: str
    hypothesis: str
    segments: list[Segment]
    unfinished_interim: str  # text left as an interim when the provider went quiet; not part of the hypothesis
    seconds: float  # wall time of the whole session, including real-time pacing of the audio
    # None in transcripts cached before these were recorded.
    realtime: bool | None = None  # audio was paced like a live mic (False: run --fast)
    finish_seconds: float | None = None  # from the end of the audio to the last text: what a user waits for

    @property
    def delivered(self) -> str:
        """The text a user ends up with: the final segments plus any interim left unfinished, which the live
        app keeps rather than drops. This is what gets scored."""
        return " ".join(t for t in (self.hypothesis, self.unfinished_interim) if t)


async def transcribe(
    provider: SpeechToTextProvider, pcm: bytes, *, realtime: bool = True
) -> tuple[list[Segment], str, float]:
    """Sends audio in 100 ms chunks (paced like a live mic unless realtime=False) and collects final segments.
    Also returns the seconds from the end of the audio to the last text event (0 if all text came before)."""
    finals: list[Segment] = []
    interim = ""
    last_event_at = time.monotonic()

    async with provider.open_session() as session:

        async def consume() -> None:
            nonlocal interim, last_event_at
            async for event in session.events():
                _record(event, finals)
                interim = event.text if event.type == "interim" else ""
                last_event_at = time.monotonic()

        def check_still_open() -> None:
            if consumer.done():
                consumer.result()  # surface a provider error mid-stream
                # A partial transcript must not be cached as if it were the whole clip.
                raise SpeechToTextError("The provider ended the session before the clip finished")

        consumer = asyncio.create_task(consume())
        try:
            for offset in range(0, len(pcm), CHUNK_BYTES):
                check_still_open()
                await session.send_audio(pcm[offset : offset + CHUNK_BYTES])
                # Yield even in fast mode, so the consumer keeps up and an early close is noticed.
                await asyncio.sleep(CHUNK_MS / 1000 if realtime else 0)
            check_still_open()
            await session.end_audio()

            stopped_at = time.monotonic()
            timeout = FLUSH_TIMEOUT_SEC
            if session.ends_when_done:
                timeout = max(timeout, len(pcm) / (SAMPLE_RATE * 2) + FINISH_GRACE_SEC)
            while not consumer.done():
                now = time.monotonic()
                # An engine that ends the session itself is waited for; otherwise quiet is taken as the end.
                idle_limit = float("inf") if session.ends_when_done else PENDING_IDLE_SEC if interim else SETTLE_SEC
                remaining = min(
                    idle_limit - (now - max(last_event_at, stopped_at)), timeout - (now - stopped_at)
                )
                if remaining <= 0:
                    break
                await asyncio.wait({consumer}, timeout=min(remaining, 0.1))
            if consumer.done():
                consumer.result()
            elif session.ends_when_done:
                # Its text is still on the way: a partial transcript must not be cached as the whole clip.
                raise SpeechToTextError(f"The provider did not finish within {timeout:.0f} s of the clip's end")
        finally:
            consumer.cancel()
            # Await it so a cancelled or failed task is never left dangling as the session closes.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await consumer
    return finals, interim, round(max(0.0, last_event_at - stopped_at), 2)


def _record(event: TranscriptEvent, finals: list[Segment]) -> None:
    if event.type == "final" and event.text.strip():
        finals.append(Segment(text=event.text.strip(), language=event.language, engine=event.engine))


_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def result_path(label: str, clip_id: str, results_dir: Path = RESULTS_DIR) -> Path:
    # The label becomes a directory name, so it must not contain path separators.
    if not _LABEL.match(label):
        raise ValueError(f"Run label {label!r} may only contain letters, digits, '.', '-' and '_'")
    return results_dir / label / f"{clip_id}.json"


def load_result(label: str, clip_id: str, results_dir: Path = RESULTS_DIR) -> Transcript | None:
    path = result_path(label, clip_id, results_dir)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    data["segments"] = [Segment(**s) for s in data["segments"]]
    data["label"] = label  # the run it is stored under, which prices it, even if its folder was renamed
    return Transcript(**data)


async def run(
    provider: SpeechToTextProvider,
    clips: list[Clip],
    *,
    label: str,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    realtime: bool = True,
    force: bool = False,
    on_progress: Callable[[str, str], None] = lambda clip_id, status: None,
) -> list[Transcript]:
    """Transcribes clips one at a time (one live session each), skipping cached clips whose audio is unchanged.
    A clip that fails is reported (status "failed: ...") and skipped; at the end SpeechToTextError names the
    failed clips, so finished ones stay cached and a re-run retries only those."""
    transcripts = []
    failed: list[str] = []
    in_a_row = 0
    last_error: SpeechToTextError | None = None
    for clip in clips:
        pcm = read_pcm(data_dir / clip.audio)
        digest = audio_hash(pcm)
        cached = None if force else load_result(label, clip.id, results_dir)
        if cached and cached.audio_sha256 == digest:
            on_progress(clip.id, "cached")
            transcripts.append(cached)
            continue

        started = time.monotonic()
        try:
            segments, interim, finish = await transcribe(provider, pcm, realtime=realtime)
        except SpeechToTextError as exc:
            failed.append(clip.id)
            last_error = exc
            in_a_row += 1
            on_progress(clip.id, f"failed: {exc}")
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise SpeechToTextError(f"{in_a_row} clips in a row failed, last: {exc}") from exc
            continue
        in_a_row = 0
        transcript = Transcript(
            clip_id=clip.id,
            audio_sha256=digest,
            label=label,
            hypothesis=" ".join(s.text for s in segments),
            segments=segments,
            unfinished_interim=interim,
            seconds=round(time.monotonic() - started, 2),
            realtime=realtime,
            finish_seconds=finish,
        )
        path = result_path(label, clip.id, results_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(transcript), ensure_ascii=False, indent=2), encoding="utf-8")
        on_progress(clip.id, "transcribed")
        transcripts.append(transcript)
    if failed:
        raise SpeechToTextError(f"{len(failed)} clip(s) failed ({', '.join(failed)}), last: {last_error}")
    return transcripts
