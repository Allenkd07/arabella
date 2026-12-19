"""Imports a folder of recordings with their correct transcripts, so a team can evaluate engines on its own audio.

The folder holds audio files (any format ffmpeg or afconvert reads) and their transcripts, either

  transcripts.csv / transcripts.tsv   header row with columns file, reference and optionally language and
                                      alternatives (other correct transcripts separated by |, e.g. a verbatim
                                      one; also accepted as alternative or verbatim). Transcript or text are
                                      accepted for reference, audio or path for file
  <name>.txt next to <name>.m4a       one transcript per recording; the language comes from --lang

A clip's id is made from its file name. Importing again skips clips already in the manifest, so after fixing
a failed recording, run the same import again.
"""

import csv
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from evaluation.dataset import append_clip, load_manifest

AUDIO_SUFFIXES = {".wav", ".m4a", ".mp3", ".ogg", ".opus", ".flac", ".aac", ".webm", ".mp4", ".caf", ".aiff"}
TRANSCRIPT_FILES = ("transcripts.csv", "transcripts.tsv")
_COLUMNS = {
    "file": ("file", "audio", "path"),
    "reference": ("reference", "transcript", "text"),
    "language": ("language", "lang"),
    "alternatives": ("alternatives", "alternative", "verbatim"),
}


@dataclass(frozen=True)
class Entry:
    source: Path
    clip_id: str
    language: str
    reference: str
    alternatives: tuple[str, ...] = ()


@dataclass
class ImportResult:
    added: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already in the manifest
    failed: dict[str, str] = field(default_factory=dict)  # clip id or file name -> reason


def clip_id_for(path: Path) -> str:
    """"Hindi Clip 01.m4a" -> "hindi-clip-01". Empty when the name has no Latin letters or digits."""
    return re.sub(r"[^a-z0-9_]+", "-", path.stem.lower()).strip("-_")


def read_entries(folder: Path, *, language: str | None = None) -> tuple[list[Entry], dict[str, str]]:
    """The clips described in folder, and problems found before converting anything (name -> reason)."""
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    table = next((folder / name for name in TRANSCRIPT_FILES if (folder / name).is_file()), None)
    rows = _table_rows(table, language) if table else _sidecar_rows(folder, language)
    if not rows:
        raise ValueError(
            f"Found no recordings with transcripts in {folder}. Add {' or '.join(TRANSCRIPT_FILES)} "
            "(columns file, reference, language) or a .txt transcript next to each recording."
        )

    entries: list[Entry] = []
    problems: dict[str, str] = {}
    by_id: dict[str, Path] = {}
    for source, reference, lang, alternatives in rows:
        name = source.name
        clip_id = clip_id_for(source)
        if not source.is_file():
            problems[name] = "recording not found"
        elif source.suffix.lower() not in AUDIO_SUFFIXES:
            problems[name] = f"not an audio file type this importer reads ({', '.join(sorted(AUDIO_SUFFIXES))})"
        elif not clip_id:
            problems[name] = "file name needs Latin letters or digits to make a clip id; rename it"
        elif by_id.get(clip_id) == source:
            problems[f"{name} (repeated row)"] = "listed more than once; the first row is used"
        elif clip_id in by_id:
            problems[name] = f"gives the same clip id {clip_id!r} as {by_id[clip_id].name}; rename one"
        elif reference is None:
            problems[name] = f"no transcript: add {source.with_suffix('.txt').name} next to it"
        elif not reference.strip():
            problems[name] = "transcript is empty"
        elif not lang:
            problems[name] = "no language: add a language column or pass --lang"
        else:
            by_id[clip_id] = source
            entries.append(Entry(source, clip_id, lang, reference.strip(), alternatives))
    return entries, problems


def import_folder(
    folder: Path,
    manifest: Path,
    *,
    language: str | None = None,
    on_progress: Callable[[str, str], None] = lambda clip_id, status: None,
) -> ImportResult:
    entries, problems = read_entries(folder, language=language)
    result = ImportResult(failed=dict(problems))
    existing = {clip.id for clip in load_manifest(manifest)}
    for entry in entries:
        if entry.clip_id in existing:
            result.skipped.append(entry.clip_id)
            on_progress(entry.clip_id, "already imported")
            continue
        try:
            append_clip(
                entry.source,
                clip_id=entry.clip_id,
                language=entry.language,
                reference=entry.reference,
                manifest=manifest,
                alternatives=entry.alternatives,
            )
        except ValueError as exc:
            result.failed[entry.source.name] = str(exc)
            on_progress(entry.clip_id, f"failed: {exc}")
            continue
        existing.add(entry.clip_id)
        result.added.append(entry.clip_id)
        on_progress(entry.clip_id, "added")
    return result


def _table_rows(table: Path, language: str | None) -> list[tuple[Path, str, str | None, tuple[str, ...]]]:
    delimiter = "\t" if table.suffix == ".tsv" else ","
    with table.open(encoding="utf-8-sig", newline="") as fh:  # -sig: spreadsheets often add a BOM
        reader = csv.DictReader(fh, delimiter=delimiter)
        headers = {(h or "").strip().lower(): h for h in reader.fieldnames or []}
        column = {key: next((headers[a] for a in aliases if a in headers), None) for key, aliases in _COLUMNS.items()}
        if column["file"] is None or column["reference"] is None:
            raise ValueError(
                f"{table.name} needs a header row with 'file' and 'reference' columns; found {list(headers) or 'none'}"
            )
        rows = []
        for row in reader:
            file_name = (row.get(column["file"]) or "").strip()
            if not file_name:
                continue
            lang = (row.get(column["language"]) or "").strip() if column["language"] else ""
            others = (row.get(column["alternatives"]) or "") if column["alternatives"] else ""
            alternatives = tuple(a.strip() for a in others.split("|") if a.strip())
            rows.append((table.parent / file_name, row.get(column["reference"]) or "", lang or language, alternatives))
        return rows


def _sidecar_rows(folder: Path, language: str | None) -> list[tuple[Path, str | None, str | None, tuple[str, ...]]]:
    rows = []
    for audio in sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES):
        transcript = audio.with_suffix(".txt")
        rows.append((audio, transcript.read_text(encoding="utf-8-sig") if transcript.is_file() else None, language, ()))
    return rows
