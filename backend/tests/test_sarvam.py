import asyncio
import io
import wave
from array import array
from contextlib import asynccontextmanager

import httpx
import pytest

from app.core.config import get_settings
from app.stt import sarvam
from app.stt.base import QUOTA_MESSAGE, UNAVAILABLE_MESSAGE, SpeechToTextError, SpeechToTextProvider, TranscriptEvent
from app.stt.factory import engine_label
from app.stt.buffered import BYTES_PER_SEC, quiet_cut
from app.stt.sarvam import SarvamProvider
from evaluation import runner


class FakeSarvam:
    """A stand-in for POST /speech-to-text that records each request's audio and form fields."""

    def __init__(self, reply=None) -> None:
        self.requests: list[dict] = []
        self.reply = reply or (lambda n, pcm: httpx.Response(200, json={"transcript": f"part {n}", "language_code": "hi-IN"}))

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        form, pcm = _parse_multipart(request)
        self.requests.append({"headers": request.headers, "form": form, "pcm": pcm})
        return self.reply(len(self.requests), pcm)


def provider(fake: FakeSarvam, *, language_codes=()) -> SarvamProvider:
    return SarvamProvider(
        api_key="sk-test", model="saaras:v4", mode="transcribe", language_codes=list(language_codes),
        transport=httpx.MockTransport(fake),
    )


async def transcribe(p: SpeechToTextProvider, pcm: bytes, chunk: int = 3200) -> list[TranscriptEvent]:
    async with p.open_session() as session:
        assert session.ends_when_done
        for offset in range(0, len(pcm), chunk):
            await session.send_audio(pcm[offset : offset + chunk])
        await session.end_audio()
        return [event async for event in session.events()]


def test_a_short_clip_is_one_request_and_one_final():
    fake = FakeSarvam()
    pcm = _tone(3)
    events = asyncio.run(transcribe(provider(fake), pcm))
    assert events == [TranscriptEvent(type="final", text="part 1", language="hi-IN")]
    [request] = fake.requests
    assert request["headers"]["api-subscription-key"] == "sk-test"
    assert request["form"] == {"model": "saaras:v4", "mode": "transcribe", "language_code": "unknown"}
    assert request["pcm"] == pcm


def test_one_language_hint_is_passed_and_several_mean_automatic_detection():
    fake = FakeSarvam()
    asyncio.run(transcribe(provider(fake, language_codes=["ml-IN"]), _tone(1)))
    asyncio.run(transcribe(provider(fake, language_codes=["hi-IN", "en-IN"]), _tone(1)))
    assert [r["form"]["language_code"] for r in fake.requests] == ["ml-IN", "unknown"]


def test_long_audio_is_cut_at_a_quiet_moment_and_sent_in_order():
    fake = FakeSarvam()
    # 23 s of speech, 1 s of silence, then 30 s of speech: the first cut must fall in the silence.
    pcm = _tone(23) + bytes(BYTES_PER_SEC) + _tone(30)
    events = asyncio.run(transcribe(provider(fake), pcm))
    assert [e.text for e in events] == [f"part {n}" for n in range(1, len(fake.requests) + 1)]
    parts = [r["pcm"] for r in fake.requests]
    assert all(len(part) <= sarvam.MAX_PART_SEC * BYTES_PER_SEC for part in parts)
    assert 23 * BYTES_PER_SEC <= len(parts[0]) <= 24 * BYTES_PER_SEC
    assert b"".join(parts) == pcm  # nothing lost or repeated


def test_one_huge_chunk_is_still_cut_into_parts_within_the_limit():
    fake = FakeSarvam()
    pcm = _tone(70)
    asyncio.run(transcribe(provider(fake), pcm, chunk=len(pcm)))
    parts = [r["pcm"] for r in fake.requests]
    assert len(parts) == 3 and all(len(part) <= sarvam.MAX_PART_SEC * BYTES_PER_SEC for part in parts)
    assert b"".join(parts) == pcm


def test_a_short_tail_is_padded_with_silence():
    fake = FakeSarvam()
    asyncio.run(transcribe(provider(fake), _tone(0.05)))
    assert len(fake.requests[0]["pcm"]) == int(sarvam.MIN_PART_SEC * BYTES_PER_SEC)


def test_no_audio_means_no_request_and_an_empty_transcript_no_event():
    fake = FakeSarvam(reply=lambda n, pcm: httpx.Response(200, json={"transcript": "  ", "language_code": None}))
    assert asyncio.run(transcribe(provider(fake), b"")) == [] and fake.requests == []
    assert asyncio.run(transcribe(provider(fake), _tone(1))) == [] and len(fake.requests) == 1


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (402, QUOTA_MESSAGE),  # out of credits
        (429, QUOTA_MESSAGE),
        (403, UNAVAILABLE_MESSAGE),  # bad key: for the operator, not the user
        (500, UNAVAILABLE_MESSAGE),
    ],
)
def test_api_errors_become_safe_messages(status, message):
    fake = FakeSarvam(reply=lambda n, pcm: httpx.Response(status, json={"error": {"message": "secret detail"}}))
    with pytest.raises(SpeechToTextError) as raised:
        asyncio.run(transcribe(provider(fake), _tone(1)))
    assert str(raised.value) == message


def test_network_failure_and_non_json_body_are_unavailable():
    def fail(request):
        raise httpx.ConnectError("unreachable")

    p = SarvamProvider(api_key="k", model="m", mode="transcribe", language_codes=[], transport=httpx.MockTransport(fail))
    with pytest.raises(SpeechToTextError, match="unavailable"):
        asyncio.run(transcribe(p, _tone(1)))
    fake = FakeSarvam(reply=lambda n, pcm: httpx.Response(200, text="<html>bad gateway</html>"))
    with pytest.raises(SpeechToTextError, match="unavailable"):
        asyncio.run(transcribe(provider(fake), _tone(1)))
    fake = FakeSarvam(reply=lambda n, pcm: httpx.Response(200, json=["not", "an", "object"]))
    with pytest.raises(SpeechToTextError, match="unavailable"):
        asyncio.run(transcribe(provider(fake), _tone(1)))


def test_missing_key_is_refused():
    with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
        SarvamProvider(api_key="", model="saaras:v4", mode="transcribe", language_codes=[])


def test_quiet_cut_finds_the_silence():
    pcm = _tone(2) + bytes(BYTES_PER_SEC // 5) + _tone(2)
    cut = quiet_cut(pcm, search_from=BYTES_PER_SEC)
    assert 2 * BYTES_PER_SEC <= cut <= 2 * BYTES_PER_SEC + BYTES_PER_SEC // 5 and cut % 2 == 0


def test_engine_label_names_sarvam_settings(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "sarvam")
    monkeypatch.setenv("SARVAM_MODE", "codemix")
    monkeypatch.setenv("STT_LANGUAGES", "hi-IN")
    get_settings.cache_clear()
    try:
        assert engine_label() == "sarvam-saaras-v4-codemix-hi-IN"
    finally:
        get_settings.cache_clear()


def test_runner_waits_for_an_engine_that_ends_the_session_itself(monkeypatch):
    """The REST round trip takes longer than the quiet spell the runner allows streaming engines."""
    monkeypatch.setattr(runner, "SETTLE_SEC", 0.05)

    async def slow(request):
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={"transcript": "कल meeting है", "language_code": "hi-IN"})

    p = SarvamProvider(api_key="k", model="m", mode="transcribe", language_codes=[], transport=httpx.MockTransport(slow))
    segments, _, finish = asyncio.run(runner.transcribe(p, _tone(1), realtime=False))
    assert [s.text for s in segments] == ["कल meeting है"]
    assert 0.25 <= finish < 2  # the reply took 0.3 s after the audio ended


def test_runner_refuses_to_cache_when_such_an_engine_does_not_finish(monkeypatch):
    monkeypatch.setattr(runner, "FLUSH_TIMEOUT_SEC", 0.1)
    monkeypatch.setattr(runner, "FINISH_GRACE_SEC", 0.0)  # waits the clip's length (1 s), then gives up

    async def hang(request):
        await asyncio.sleep(5)

    p = SarvamProvider(api_key="k", model="m", mode="transcribe", language_codes=[], transport=httpx.MockTransport(hang))
    with pytest.raises(SpeechToTextError, match="did not finish"):
        asyncio.run(runner.transcribe(p, _tone(1), realtime=False))


def test_live_route_waits_for_an_engine_that_ends_the_session_itself(client, monkeypatch):
    from app.api.routes import live
    from app.main import app
    from app.stt.factory import get_stt_provider

    monkeypatch.setattr(live, "SETTLE_SEC", 0.05)

    async def slow(request):
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={"transcript": "hello", "language_code": "en-IN"})

    p = SarvamProvider(api_key="k", model="m", mode="transcribe", language_codes=[], transport=httpx.MockTransport(slow))
    app.dependency_overrides[get_stt_provider] = lambda: p
    with client.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(_tone(1))
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "final", "text": "hello", "language": "en-IN"}
        assert ws.receive_json() == {"type": "done"}


def _tone(seconds: float) -> bytes:
    """Loud square wave: never the quietest window."""
    samples = int(seconds * sarvam.SAMPLE_RATE)
    return array("h", [8000 if (i // 20) % 2 else -8000 for i in range(samples)]).tobytes()


def _parse_multipart(request: httpx.Request) -> tuple[dict, bytes]:
    boundary = request.headers["content-type"].split("boundary=")[1].encode()
    form, pcm = {}, b""
    for part in request.content.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, body = part.split(b"\r\n\r\n", 1)
        body = body.removesuffix(b"\r\n")
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        if name == "file":
            with wave.open(io.BytesIO(body)) as wav:
                assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16_000, 1, 2)
                pcm = wav.readframes(wav.getnframes())
        else:
            form[name] = body.decode()
    return form, pcm


def test_live_route_logs_when_such_an_engine_does_not_finish(client, monkeypatch, caplog):
    from app.api.routes import live
    from app.main import app
    from app.stt.factory import get_stt_provider

    monkeypatch.setattr(live, "FLUSH_TIMEOUT_SEC", 0.2)

    async def hang(request):
        await asyncio.sleep(5)

    p = SarvamProvider(api_key="k", model="m", mode="transcribe", language_codes=[], transport=httpx.MockTransport(hang))
    app.dependency_overrides[get_stt_provider] = lambda: p
    with client.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(_tone(1))
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "done"}
    assert "did not finish" in caplog.text
