from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Loaded from environment variables, then backend/.env. Fields without a default are required."""

    # Absolute path, so .env is found from any working directory.
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str

    # "gemini" (Gemini Live, streaming), "sarvam" (Sarvam REST API), "whisper" (local faster-whisper) or "router"
    # (picks an engine per language from STT_ROUTES and falls back to the next one on failure; app/stt/router.py).
    stt_provider: str
    # Language -> engines in order of preference; "*" covers every other language and no hint.
    stt_routes: str = "*=sarvam>gemini"
    # Checked when the selected provider starts, so a Sarvam-only setup needs no Gemini key and vice versa.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-transcribe-live"
    stt_mode: str = "VERBATIM"
    sarvam_api_key: str = ""
    sarvam_model: str = "saaras:v4"
    # auto (default: codemix for Hindi and English, transcribe for other languages), transcribe, verbatim,
    # codemix (English words in Latin letters), translit or translate.
    sarvam_mode: str = "auto"
    # Any faster-whisper model name (tiny … large-v3, large-v3-turbo) or a local model folder.
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "auto"  # auto, cpu or cuda
    whisper_compute_type: str = "int8"  # int8 is fastest on CPU; float16 on GPU
    # Comma-separated BCP-47 codes; empty = automatic detection.
    stt_languages: str = ""
    # Clean-up of the engine's text (app/postprocess). "as_is" leaves it untouched.
    # mixed: Hindi words in Devanagari, English words in Latin letters.
    transcript_script: Literal["as_is", "mixed"] = "as_is"
    # normalized: one number format ("5:00 p.m." -> "5 pm", "2,500" -> "2500").
    transcript_numbers: Literal["as_is", "normalized"] = "as_is"

    # App-wide live sessions per day (Pacific time, like the Gemini quota); empty = no app-level cap.
    stt_daily_session_limit: int | None = None

    # Comma-separated; empty = same origin only (FastAPI serves the frontend, Vite proxies in dev).
    cors_origins: str = ""

    frontend_dist: Path = BACKEND_DIR.parent / "frontend" / "dist"

    @field_validator("database_url")
    @classmethod
    def normalize_db_url(cls, value: str) -> str:
        # Render provides "postgres://"; SQLAlchemy needs the psycopg driver in the scheme.
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        return value

    @field_validator("stt_daily_session_limit", mode="before")
    @classmethod
    def empty_limit_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @property
    def cleanup_steps(self) -> list[str]:
        """Names of the app.postprocess steps these settings turn on."""
        return [step for step, on in (("mixed", self.transcript_script == "mixed"),
                                      ("numbers", self.transcript_numbers == "normalized")) if on]

    @property
    def language_codes(self) -> list[str]:
        return [code.strip() for code in self.stt_languages.split(",") if code.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # populated from the environment
