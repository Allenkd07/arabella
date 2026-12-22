"""Routing between speech-to-text engines: a per-language engine table plus automatic fallback.

STT_ROUTES (used when STT_PROVIDER=router) maps a language to engines in order of preference, e.g.
"hi=sarvam>gemini, ml=sarvam, *=sarvam>gemini". The session's language hint (STT_LANGUAGES, or a clip's language
in the evaluation harness) picks the route: a single hint "hi-IN" uses the "hi" route; no hint, several hints or a
language without a route use "*", which is required.

Fallback: if an engine fails before it has sent any text (no quota, network down, bad key at connect time), the
next engine in the route takes over and the audio sent so far is replayed to it, so the user loses nothing. Once
text has been sent a failure ends the session as before: the new engine could not tell where the old one stopped,
so the user would get repeated text. Audio kept for replay is capped at MAX_REPLAY_SEC; past it fallback is off.
Every event carries the name of the engine that produced it.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
import contextlib
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace

from app.stt.base import SAMPLE_RATE, SpeechToTextError, SpeechToTextProvider, SpeechToTextSession, TranscriptEvent

logger = logging.getLogger(__name__)

ENGINES = ("gemini", "sarvam", "whisper")
DEFAULT_ROUTE = "*"
MAX_REPLAY_SEC = 60
REPLAY_CHUNK_BYTES = SAMPLE_RATE * 2 // 10  # 100 ms, the size the browser sends


def parse_routes(spec: str, names: tuple[str, ...] | None = ENGINES, setting: str = "STT_ROUTES") -> dict[str, list[str]]:
    """ "hi=sarvam>gemini, *=sarvam" -> {"hi": ["sarvam", "gemini"], "*": ["sarvam"]}. Raises ValueError.
    names: the engines allowed, or None for any name (the evaluation harness routes between run labels);
    setting: what the error messages call the spec."""
    routes: dict[str, list[str]] = {}
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        language, sep, chain = entry.partition("=")
        language = language.strip().lower()
        engines = [e.strip() if names is None else e.strip().lower() for e in chain.split(">")]
        if not sep or not language or not all(engines):
            raise ValueError(f"{setting} entry {entry!r} should look like hi=sarvam>gemini")
        if names is not None and (unknown := [e for e in engines if e not in names]):
            raise ValueError(f"{setting} names unknown engine(s) {', '.join(unknown)}; use {', '.join(names)}")
        if len(set(engines)) != len(engines):
            raise ValueError(f"{setting} entry {entry!r} names an engine twice")
        if language in routes:
            raise ValueError(f"{setting} has two routes for {language!r}")
        routes[language] = engines
    if DEFAULT_ROUTE not in routes:
        raise ValueError(f"{setting} needs a default route for other languages, e.g. *=sarvam (got {spec!r})")
    return routes


def route_key(language_codes: list[str], routes: dict[str, list[str]]) -> str:
    """The route for a session's language hint: its language if there is exactly one and it has a route."""
    if len(language_codes) == 1:
        language = language_codes[0].lower().split("-")[0]
        if language in routes:
            return language
    return DEFAULT_ROUTE


class FallbackSession(SpeechToTextSession):
    def __init__(self, chain: list[tuple[str, SpeechToTextProvider]]) -> None:
        self._chain = chain
        self._next = 0  # index of the next engine to try
        self._name = ""
        self._session: SpeechToTextSession | None = None
        self._stack: AsyncExitStack | None = None
        self._generation = 0  # bumped on every switch, so one failure seen twice switches only once
        self._replay: bytearray | None = bytearray()  # audio sent so far; None once fallback is off
        self._ended = False
        self._failed: SpeechToTextError | None = None  # set once the session can't go on
        self._replaced = asyncio.Event()  # set when the current engine is replaced or the session fails
        self._lock = asyncio.Lock()

    @property
    def ends_when_done(self) -> bool:
        return self._session.ends_when_done if self._session else False

    async def start(self) -> None:
        async with self._lock:
            await self._open_next(None)

    async def send_audio(self, pcm: bytes) -> None:
        async with self._lock:
            if self._replay is not None:
                self._replay.extend(pcm)
                if len(self._replay) > MAX_REPLAY_SEC * SAMPLE_RATE * 2:
                    self._replay = None
            generation = self._generation
            try:
                await self._current().send_audio(pcm)
            except SpeechToTextError as exc:
                await self._fail_over(exc, generation)

    async def end_audio(self) -> None:
        async with self._lock:
            self._ended = True
            generation = self._generation
            try:
                await self._current().end_audio()
            except SpeechToTextError as exc:
                await self._fail_over(exc, generation)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            generation, session, name, replaced = self._generation, self._current(), self._name, self._replaced
            stream = session.events()
            try:
                while True:
                    # Each event is awaited alongside `replaced`, so a switch made by send_audio() is followed at
                    # once, whether or not the closed engine's own stream ever ends.
                    step = asyncio.ensure_future(anext(stream))
                    waiter = asyncio.ensure_future(replaced.wait())
                    try:
                        await asyncio.wait({step, waiter}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        waiter.cancel()
                        if not step.done():
                            step.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await step
                    if step.cancelled() or generation != self._generation:
                        if not step.cancelled():
                            step.exception()  # an error from the replaced engine is dropped, not left unretrieved
                        break  # replaced (or failed for good): the next engine has the audio
                    try:
                        event = step.result()
                    except StopAsyncIteration:
                        return
                    except SpeechToTextError as exc:
                        async with self._lock:
                            await self._fail_over(exc, generation)
                        break
                    self._replay = None  # text has reached the caller: replaying elsewhere would repeat it
                    yield replace(event, engine=name)
            finally:
                with contextlib.suppress(Exception):
                    await stream.aclose()

    async def aclose(self) -> None:
        if self._stack:
            stack, self._stack, self._session = self._stack, None, None
            await stack.aclose()

    def _current(self) -> SpeechToTextSession:
        if self._failed is not None:
            raise self._failed  # the other task (audio or events) sees the same user-safe error
        if self._session is None:
            raise RuntimeError("FallbackSession used before start() or after aclose()")
        return self._session

    async def _fail_over(self, exc: SpeechToTextError, generation: int) -> None:
        """Called with the lock held. Moves to the next engine, unless another caller already did."""
        if generation != self._generation:
            return
        if self._replay is None or self._next >= len(self._chain):
            self._fail(exc)
            raise exc
        logger.warning("Speech-to-text engine %s failed before sending text (%s); trying the next one", self._name, exc)
        if self._stack:
            stack, self._stack, self._session = self._stack, None, None
            try:
                await stack.aclose()
            except Exception:
                logger.warning("Error closing the failed %s session", self._name, exc_info=True)
        await self._open_next(exc)

    async def _open_next(self, error: SpeechToTextError | None) -> None:
        """Opens the next engine that connects and replays the audio so far to it; raises if none is left."""
        while self._next < len(self._chain):
            name, provider = self._chain[self._next]
            self._next += 1
            stack = AsyncExitStack()
            try:
                session = await stack.enter_async_context(provider.open_session())
                replay = bytes(self._replay or b"")
                for offset in range(0, len(replay), REPLAY_CHUNK_BYTES):
                    await session.send_audio(replay[offset : offset + REPLAY_CHUNK_BYTES])
                if self._ended:
                    await session.end_audio()
            except SpeechToTextError as exc:
                logger.warning("Speech-to-text engine %s failed to start (%s)", name, exc)
                await stack.aclose()
                error = exc
                continue
            except BaseException:
                await stack.aclose()
                raise
            self._stack, self._session, self._name = stack, session, name
            self._generation += 1
            replaced, self._replaced = self._replaced, asyncio.Event()
            replaced.set()
            return
        assert error is not None  # the chain is never empty
        self._fail(error)
        raise error

    def _fail(self, error: SpeechToTextError) -> None:
        """Ends the session: the other task (audio or events) gets this user-safe error, not a stale engine."""
        self._failed = error
        self._generation += 1
        self._replaced.set()


class FallbackProvider(SpeechToTextProvider):
    """Opens the first engine of the chain that works; see the module docstring."""

    def __init__(self, chain: list[tuple[str, SpeechToTextProvider]]) -> None:
        if not chain:
            raise ValueError("FallbackProvider needs at least one engine")
        self.chain = chain

    def with_previous_language(self, language: str) -> "FallbackProvider":
        return FallbackProvider([(name, engine.with_previous_language(language)) for name, engine in self.chain])

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[FallbackSession]:
        session = FallbackSession(self.chain)
        try:
            await session.start()
            yield session
        finally:
            await session.aclose()
