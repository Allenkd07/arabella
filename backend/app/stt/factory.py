import hashlib
import re
from functools import lru_cache

from app.core.config import get_settings
from app.postprocess import pipeline
from app.stt.base import SpeechToTextProvider
from app.stt.postprocessed import PostProcessedProvider
from app.stt.router import DEFAULT_ROUTE, FallbackProvider, parse_routes, route_key


def build_engine(language_codes: list[str] | None = None) -> SpeechToTextProvider:
    """The raw engine selected by STT_PROVIDER, without clean-up (the evaluation harness caches its output).
    language_codes overrides STT_LANGUAGES, e.g. with a clip's language; [] means automatic detection.
    With STT_PROVIDER=router the language picks a route from STT_ROUTES, and its engines are built now, so a
    missing key fails at startup rather than when a fallback is needed."""
    settings = get_settings()
    languages = settings.language_codes if language_codes is None else language_codes
    if settings.stt_provider == "router":
        routes = parse_routes(settings.stt_routes)
        chain = routes[route_key(languages, routes)]
        return FallbackProvider([(name, _build(name, languages)) for name in chain])
    return _build(settings.stt_provider, languages)


def _build(provider: str, languages: list[str]) -> SpeechToTextProvider:
    settings = get_settings()
    if provider == "gemini":
        from app.stt.gemini_live import GeminiLiveProvider

        return GeminiLiveProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            language_codes=languages,
            mode=settings.stt_mode,
        )
    if provider == "sarvam":
        from app.stt.sarvam import SarvamProvider

        return SarvamProvider(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_model,
            mode=settings.sarvam_mode,
            language_codes=languages,
        )
    if provider == "whisper":
        from app.stt.whisper import WhisperProvider

        return WhisperProvider(
            model=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            language_codes=languages,
        )
    raise ValueError(f"Unknown STT provider: {provider}")


def engine_label(*, per_clip_language: bool = False) -> str:
    """Names the engine and every setting that changes its output, e.g. sarvam-saaras-v4-auto. The
    evaluation harness caches transcripts under this label, so a config change never reuses old results.
    per_clip_language: each clip's language tag replaces STT_LANGUAGES, marked "-cliplang"."""
    settings = get_settings()
    if settings.stt_provider == "router":
        # Readable route table plus a hash of every engine's settings, so changing any of them starts a new label.
        routes = parse_routes(settings.stt_routes)
        table = "_".join(f"{'other' if lang == DEFAULT_ROUTE else lang}-{'-'.join(chain)}" for lang, chain in routes.items())
        engines = sorted({name for chain in routes.values() for name in chain})
        digest = hashlib.sha1(" ".join(_engine_label(name) for name in engines).encode()).hexdigest()[:6]
        label = f"router-{table}-{digest}"
    else:
        label = _engine_label(settings.stt_provider)
    if per_clip_language:
        label += "-cliplang"
    elif settings.language_codes:
        label += "-" + "_".join(settings.language_codes)
    return re.sub(r"[^A-Za-z0-9._-]", "-", label)  # labels are directory names


def _engine_label(provider: str) -> str:
    settings = get_settings()
    if provider == "sarvam":
        return f"sarvam-{settings.sarvam_model}-{settings.sarvam_mode.lower()}"
    if provider == "whisper":
        return f"whisper-{settings.whisper_model.rstrip('/').split('/')[-1]}-{settings.whisper_compute_type}"
    return f"{provider}-{settings.gemini_model}-{settings.stt_mode.lower()}"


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
