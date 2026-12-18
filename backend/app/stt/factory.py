import re
from functools import lru_cache

from app.core.config import get_settings
from app.postprocess import pipeline
from app.stt.base import SpeechToTextProvider
from app.stt.postprocessed import PostProcessedProvider


def build_engine(language_codes: list[str] | None = None) -> SpeechToTextProvider:
    """The raw engine selected by STT_PROVIDER, without clean-up (the evaluation harness caches its output).
    language_codes overrides STT_LANGUAGES, e.g. with a clip's language; [] means automatic detection."""
    settings = get_settings()
    languages = settings.language_codes if language_codes is None else language_codes
    if settings.stt_provider == "gemini":
        from app.stt.gemini_live import GeminiLiveProvider

        return GeminiLiveProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            language_codes=languages,
            mode=settings.stt_mode,
        )
    if settings.stt_provider == "sarvam":
        from app.stt.sarvam import SarvamProvider

        return SarvamProvider(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_model,
            mode=settings.sarvam_mode,
            language_codes=languages,
        )
    if settings.stt_provider == "whisper":
        from app.stt.whisper import WhisperProvider

        return WhisperProvider(
            model=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            language_codes=languages,
        )
    raise ValueError(f"Unknown STT provider: {settings.stt_provider}")


def engine_label(*, per_clip_language: bool = False) -> str:
    """Names the engine and every setting that changes its output, e.g. sarvam-saaras-v4-transcribe. The
    evaluation harness caches transcripts under this label, so a config change never reuses old results.
    per_clip_language: each clip's language tag replaces STT_LANGUAGES, marked "-cliplang"."""
    settings = get_settings()
    if settings.stt_provider == "sarvam":
        label = f"sarvam-{settings.sarvam_model}-{settings.sarvam_mode.lower()}"
    elif settings.stt_provider == "whisper":
        label = f"whisper-{settings.whisper_model.rstrip('/').split('/')[-1]}-{settings.whisper_compute_type}"
    else:
        label = f"{settings.stt_provider}-{settings.gemini_model}-{settings.stt_mode.lower()}"
    if per_clip_language:
        label += "-cliplang"
    elif settings.language_codes:
        label += "-" + "_".join(settings.language_codes)
    return re.sub(r"[^A-Za-z0-9._-]", "-", label)  # labels are directory names


@lru_cache
def get_stt_provider() -> SpeechToTextProvider:
    """The engine plus the clean-up selected by TRANSCRIPT_*; this is what the live route uses."""
    engine = build_engine()
    steps = get_settings().cleanup_steps
    if not steps:
        return engine
    transform = pipeline(steps)
    transform("")  # load word lists now, so a broken list fails at startup rather than mid-session
    return PostProcessedProvider(engine, transform)
