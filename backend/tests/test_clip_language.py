import pytest

from app.core.config import get_settings
from app.stt.factory import build_engine, engine_label
from evaluation.__main__ import clip_language_codes


@pytest.fixture
def sarvam_settings(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "sarvam")
    monkeypatch.setenv("SARVAM_API_KEY", "k")
    monkeypatch.setenv("STT_LANGUAGES", "hi-IN")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_clip_language_codes():
    assert clip_language_codes("hi") == ["hi-IN"]
    assert clip_language_codes(" ML ") == ["ml-IN"]
    assert clip_language_codes("hi-en") == []  # code-switched: the engine detects the language
    assert clip_language_codes("") == []


def test_cliplang_label_replaces_the_configured_languages(sarvam_settings):
    assert engine_label() == "sarvam-saaras-v4-transcribe-hi-IN"
    assert engine_label(per_clip_language=True) == "sarvam-saaras-v4-transcribe-cliplang"


def test_build_engine_language_override(sarvam_settings):
    assert build_engine()._language_code == "hi-IN"  # STT_LANGUAGES
    assert build_engine(["ml-IN"])._language_code == "ml-IN"
    assert build_engine([])._language_code == "unknown"  # [] = automatic, not STT_LANGUAGES
