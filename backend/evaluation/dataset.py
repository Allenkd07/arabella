"""The reference set: 16 kHz mono PCM16 WAV clips listed in data/manifest.jsonl with their correct transcripts."""

import hashlib
import json
import re
import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from app.stt.base import SAMPLE_RATE

EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"
MANIFEST = DATA_DIR / "manifest.jsonl"

_CLIP_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class Clip:
    id: str
    audio: str  # path relative to the data directory
    language: str  # tag used to group scores, e.g. "hi", "ml", "en", "hi-en" for code-switched speech
    reference: str  # the correct transcript, in the script you want the output in
    # Other correct transcripts, e.g. a verbatim one beside a normalized one; a clip is scored against whichever
    # of reference and alternatives the engine's text is closest to.
    alternatives: tuple[str, ...] = ()

    @property
    def references(self) -> tuple[str, ...]:
        return (self.reference, *self.alternatives)


def load_manifest(manifest: Path = MANIFEST) -> list[Clip]:
    if not manifest.exists():
        return []
    clips = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            data["alternatives"] = tuple(data.get("alternatives", ()))
            clips.append(Clip(**data))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{manifest.name} line {line_no}: {exc}") from exc
    ids = [clip.id for clip in clips]
    if duplicates := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"Duplicate clip ids in {manifest.name}: {sorted(duplicates)}")
    return clips


def read_pcm(path: Path) -> bytes:
    """Returns raw PCM frames, refusing anything but the provider audio contract (16 kHz, mono, 16-bit)."""
    if not path.exists():
        raise ValueError(f"Audio file not found: {path}")
    with wave.open(str(path), "rb") as wav:
        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
        if fmt != (SAMPLE_RATE, 1, 2):
            raise ValueError(
                f"{path.name} is {fmt[0]} Hz, {fmt[1]} channel(s), {8 * fmt[2]}-bit; "
                f"expected {SAMPLE_RATE} Hz mono 16-bit. Add clips with `python -m evaluation add`."
            )
        return wav.readframes(wav.getnframes())


def audio_hash(pcm: bytes) -> str:
    return hashlib.sha256(pcm).hexdigest()


def add_clip(source: Path, *, clip_id: str, language: str, reference: str, manifest: Path = MANIFEST) -> Clip:
    """Converts a recording to the contract format and appends it to the manifest."""
    if any(clip.id == clip_id for clip in load_manifest(manifest)):
        raise ValueError(f"Clip id {clip_id!r} already exists")
    return append_clip(source, clip_id=clip_id, language=language, reference=reference, manifest=manifest)


def append_clip(
    source: Path, *, clip_id: str, language: str, reference: str, manifest: Path, alternatives: tuple[str, ...] = ()
) -> Clip:
    """add_clip without the duplicate check, for callers that already checked the whole manifest once."""
    if not _CLIP_ID.match(clip_id):
        raise ValueError("Clip id must be lowercase letters, digits, '-' or '_'")
    if not language.strip():
        raise ValueError("Language tag is empty")
    if not reference.strip():
        raise ValueError("Reference transcript is empty")
    if not source.is_file():
        raise ValueError(f"Recording not found: {source}")
    target = manifest.parent / "clips" / f"{clip_id}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    convert_audio(source, target)
    others = tuple(a.strip() for a in alternatives if a.strip() and a.strip() != reference.strip())
    clip = Clip(
        id=clip_id, audio=f"clips/{clip_id}.wav", language=language.strip(), reference=reference.strip(), alternatives=others
    )
    record = asdict(clip)
    if not others:
        del record["alternatives"]  # manifests without alternatives stay as they were
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return clip


def convert_audio(source: Path, target: Path) -> None:
    """Writes source (m4a, mp3, wav, ogg, …) as 16 kHz mono 16-bit WAV. Uses ffmpeg when it is installed,
    otherwise afconvert, which ships with macOS."""
    if shutil.which("ffmpeg"):
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                   "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(target)]
    elif shutil.which("afconvert"):
        command = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(source), str(target)]
    else:
        raise ValueError("Converting audio needs ffmpeg (or afconvert on macOS); install ffmpeg")
    converted = subprocess.run(command, capture_output=True, text=True)
    try:
        if converted.returncode != 0:
            detail = (converted.stderr or converted.stdout).strip()
            raise ValueError(f"Could not convert {source.name}: {detail or command[0] + ' failed'}")
        read_pcm(target)  # verify the conversion
    except ValueError:
        target.unlink(missing_ok=True)
        raise
