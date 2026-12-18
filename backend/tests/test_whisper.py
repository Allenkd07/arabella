import asyncio
from array import array
from types import SimpleNamespace

import pytest

from app.core.config import get_settings
from app.stt.base import SpeechToTextError, TranscriptEvent
from app.stt.factory import engine_label
from app.stt.whisper import MAX_PART_SEC, WhisperProvider

pytest.importorskip("numpy")  # comes with faster-whisper (requirements-whisper.txt)


class FakeWhisper:
    """faster-whisper's transcribe(): records each call, returns lazily decoded segments and info."""

    def __init__(self, texts=("namaste", " duniya "), language="hi", fail=False) -> None:
        self.calls: list[dict] = []
        self.texts, self.language, self.fail = texts, language, fail

    def transcribe(self, audio, **options):
        if self.fail:
            raise RuntimeError("model crashed")
        self.calls.append({"samples": len(audio), "peak": float(abs(audio).max()) if len(audio) else 0.0, **options})
        return (SimpleNamespace(text=t) for t in self.texts), SimpleNamespace(language=self.language)


def provider(fake, language_codes=()) -> WhisperProvider:
    return WhisperProvider(model="x", device="cpu", compute_type="int8", language_codes=list(language_codes), whisper_model=fake)


async def transcribe(p, pcm: bytes, chunk: int = 3200) -> list[TranscriptEvent]:
    async with p.open_session() as session:
        assert session.ends_when_done
        for offset in range(0, len(pcm), chunk):
            await session.send_audio(pcm[offset : offset + chunk])
        await session.end_audio()
        return [event async for event in session.events()]


def test_a_clip_becomes_one_final_with_whisper_options():
    fake = FakeWhisper()
    events = asyncio.run(transcribe(provider(fake), _tone(2)))
    assert events == [TranscriptEvent(type="final", text="namaste duniya", language="hi")]
    [call] = fake.calls
    assert call["samples"] == 2 * 16_000 and 0.24 < call["peak"] <= 1.0  # scaled to [-1, 1]
    assert call["language"] is None and call["vad_filter"] is True and call["condition_on_previous_text"] is False


def test_one_language_hint_becomes_a_whisper_language_code():
    fake = FakeWhisper()
    asyncio.run(transcribe(provider(fake, ["ml-IN"]), _tone(1)))
    asyncio.run(transcribe(provider(fake, ["hi-IN", "en-IN"]), _tone(1)))
    assert [c["language"] for c in fake.calls] == ["ml", None]


def test_long_audio_is_sent_in_parts_within_whispers_window():
    fake = FakeWhisper()
    asyncio.run(transcribe(provider(fake), _tone(70)))
    assert len(fake.calls) == 3 and all(c["samples"] <= MAX_PART_SEC * 16_000 for c in fake.calls)
    assert sum(c["samples"] for c in fake.calls) == 70 * 16_000  # no padding: Whisper takes short audio


def test_silence_gives_no_event_and_a_model_error_a_safe_message():
    assert asyncio.run(transcribe(provider(FakeWhisper(texts=())), _tone(1))) == []
    with pytest.raises(SpeechToTextError, match="unavailable"):
        asyncio.run(transcribe(provider(FakeWhisper(fail=True)), _tone(1)))


def test_engine_label_names_whisper_settings(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "whisper")
    monkeypatch.setenv("WHISPER_MODEL", "/models/my-whisper/")
    get_settings.cache_clear()
    try:
        assert engine_label() == "whisper-my-whisper-int8"
    finally:
        get_settings.cache_clear()


def _tone(seconds: float) -> bytes:
    samples = int(seconds * 16_000)
    return array("h", [8000 if (i // 20) % 2 else -8000 for i in range(samples)]).tobytes()
