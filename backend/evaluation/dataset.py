"""The reference set: 16 kHz mono PCM16 WAV clips listed in data/manifest.jsonl with their correct transcripts."""

import hashlib
import json
import re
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


def load_manifest(manifest: Path = MANIFEST) -> list[Clip]:
    if not manifest.exists():
        return []
    clips = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            clips.append(Clip(**json.loads(line)))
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
    """Converts any audio macOS can read (m4a, mp3, wav…) to the contract format and appends it to the manifest."""
    if not _CLIP_ID.match(clip_id):
        raise ValueError("Clip id must be lowercase letters, digits, '-' or '_'")
    if not reference.strip():
        raise ValueError("Reference transcript is empty")
    if any(clip.id == clip_id for clip in load_manifest(manifest)):
        raise ValueError(f"Clip id {clip_id!r} already exists")
    if not source.is_file():
        raise ValueError(f"Recording not found: {source}")
    target = manifest.parent / "clips" / f"{clip_id}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    # afconvert ships with macOS: 16-bit little-endian PCM at 16 kHz, downmixed to mono.
    converted = subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(source), str(target)],
        capture_output=True,
        text=True,
    )
    if converted.returncode != 0:
        target.unlink(missing_ok=True)
        detail = (converted.stderr or converted.stdout).strip()
        raise ValueError(f"Could not convert {source.name}: {detail or 'afconvert failed'}")
    read_pcm(target)  # verify the conversion
    clip = Clip(id=clip_id, audio=f"clips/{clip_id}.wav", language=language, reference=reference.strip())
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(clip), ensure_ascii=False) + "\n")
    return clip
