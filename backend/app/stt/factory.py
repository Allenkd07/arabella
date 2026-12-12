from functools import lru_cache

from app.core.config import get_settings
from app.postprocess import get_transform
from app.stt.base import SpeechToTextProvider
from app.stt.postprocessed import PostProcessedProvider


def build_engine() -> SpeechToTextProvider:
    """The raw engine selected by STT_PROVIDER, without clean-up (the evaluation harness caches its output)."""
    settings = get_settings()
    if settings.stt_provider == "gemini":
        from app.stt.gemini_live import GeminiLiveProvider

        return GeminiLiveProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            language_codes=settings.language_codes,
            mode=settings.stt_mode,
        )
    raise ValueError(f"Unknown STT provider: {settings.stt_provider}")


@lru_cache
def get_stt_provider() -> SpeechToTextProvider:
    """The engine plus the clean-up selected by TRANSCRIPT_SCRIPT; this is what the live route uses."""
    engine = build_engine()
    script = get_settings().transcript_script
    if script == "as_is":
        return engine
    transform = get_transform(script)
    transform("")  # load its word lists now, so a broken list fails at startup rather than mid-session
    return PostProcessedProvider(engine, transform)
