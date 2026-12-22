"""Waiting for a speech-to-text session's last text after the audio has ended.

Shared by the live WebSocket route and the Pipecat service: after end_audio() the caller forwards events until the
engine goes quiet: settle_sec after the last event if it was final, pending_idle_sec if an interim is still open,
and never later than flush_timeout_sec. An engine that ends the session itself (ends_when_done) is waited for up to
flush_timeout_sec.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field

from app.stt.base import SpeechToTextSession, TranscriptEvent

logger = logging.getLogger(__name__)

SETTLE_SEC = 1.5
PENDING_IDLE_SEC = 3.0
FLUSH_TIMEOUT_SEC = 10.0


@dataclass
class Progress:
    """What the forwarder has seen; it calls note() for every event it forwards."""

    last_event_at: float = field(default_factory=time.monotonic)
    interim_pending: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def note(self, event: TranscriptEvent) -> None:
        self.last_event_at = time.monotonic()
        self.interim_pending = event.type == "interim"
        self.changed.set()


async def settle(
    forwarder: asyncio.Task,
    progress: Progress,
    session: SpeechToTextSession,
    *,
    settle_sec: float = SETTLE_SEC,
    pending_idle_sec: float = PENDING_IDLE_SEC,
    flush_timeout_sec: float = FLUSH_TIMEOUT_SEC,
) -> None:
    """After end_audio(), waits for the forwarder to pass on the provider's remaining text until it goes quiet.
    Re-raises the forwarder's error. Leaves the forwarder running if the wait timed out: the caller cancels it.

    Waiting for the provider to end its turn is not enough: if the last segment was finalised before
    the audio ended, no further turn arrives and the session would idle until the hard timeout.
    """
    stopped_at = time.monotonic()
    while not forwarder.done():
        now = time.monotonic()
        idle_limit = pending_idle_sec if progress.interim_pending else settle_sec
        if session.ends_when_done:  # the engine ends the session itself; wait for it up to the hard timeout
            idle_limit = float("inf")
        remaining = min(
            idle_limit - (now - max(progress.last_event_at, stopped_at)),
            flush_timeout_sec - (now - stopped_at),
        )
        if remaining <= 0:
            if session.ends_when_done:
                logger.warning("Provider did not finish within %s s of stop; the rest of the transcript is lost", flush_timeout_sec)
            elif progress.interim_pending:
                logger.info("Provider left an interim segment unfinalised; the client keeps it")
            return
        # Wake on new events too: a final arriving during the wait shortens the remaining idle limit.
        progress.changed.clear()
        changed = asyncio.create_task(progress.changed.wait())
        await asyncio.wait({forwarder, changed}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        changed.cancel()
    forwarder.result()  # re-raises a provider error
