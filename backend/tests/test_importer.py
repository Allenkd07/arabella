import shutil
import wave

import pytest

from evaluation import dataset
from evaluation.dataset import load_manifest
from evaluation.importer import clip_id_for, import_folder, read_entries


@pytest.fixture(autouse=True)
def copy_instead_of_convert(monkeypatch):
    """The tests' recordings are already 16 kHz mono WAV, so converting is a copy; no ffmpeg/afconvert needed."""
    monkeypatch.setattr(dataset, "convert_audio", lambda source, target: shutil.copyfile(source, target))


def test_clip_id_from_file_name():
    assert clip_id_for(dataset.Path("Hindi Clip 01.m4a")) == "hindi-clip-01"
    assert clip_id_for(dataset.Path("call_2.wav")) == "call_2"
    assert clip_id_for(dataset.Path("कॉल.wav")) == ""


def test_import_csv_with_aliases_bom_and_default_language(tmp_path):
    source = tmp_path / "calls"
    _wav(source / "Call One.wav")
    _wav(source / "call_2.wav")
    (source / "transcripts.csv").write_text(
        "﻿File,Transcript,Language\nCall One.wav,कल meeting है,hi-en\ncall_2.wav,ഞാൻ നാളെ വരില്ല,\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "ws" / "manifest.jsonl"
    manifest.parent.mkdir()
    result = import_folder(source, manifest, language="ml")
    assert result.added == ["call-one", "call_2"] and not result.failed
    clips = load_manifest(manifest)
    assert [(c.id, c.language, c.reference) for c in clips] == [
        ("call-one", "hi-en", "कल meeting है"),
        ("call_2", "ml", "ഞാൻ നാളെ വരില്ല"),
    ]
    assert dataset.read_pcm(manifest.parent / clips[0].audio)


def test_import_tsv(tmp_path):
    _wav(tmp_path / "a.wav")
    (tmp_path / "transcripts.tsv").write_text("file\treference\tlanguage\na.wav\thello, there\ten\n", encoding="utf-8")
    entries, problems = read_entries(tmp_path)
    assert [(e.clip_id, e.reference, e.language) for e in entries] == [("a", "hello, there", "en")] and not problems


def test_import_text_files_next_to_recordings(tmp_path):
    _wav(tmp_path / "a.wav")
    _wav(tmp_path / "b.wav")
    (tmp_path / "a.txt").write_text("hello there\n", encoding="utf-8")
    entries, problems = read_entries(tmp_path, language="en")
    assert [(e.clip_id, e.reference) for e in entries] == [("a", "hello there")]
    assert problems == {"b.wav": "no transcript: add b.txt next to it"}


def test_problems_are_reported_per_file_and_the_rest_imported(tmp_path):
    for name in ("ok.wav", "Dup.wav", "dup.mp3", "कॉल.wav", "empty.wav", "notes.docx"):
        _wav(tmp_path / name)
    (tmp_path / "transcripts.csv").write_text(
        "file,reference,language\n"
        "ok.wav,hello,en\nDup.wav,one,en\ndup.mp3,two,en\nकॉल.wav,x,hi\nempty.wav,  ,en\n"
        "missing.wav,x,en\nnotes.docx,x,en\nok.wav,hello,\n",
        encoding="utf-8",
    )
    entries, problems = read_entries(tmp_path)
    assert [e.clip_id for e in entries] == ["ok", "dup"]
    assert set(problems) == {"dup.mp3", "कॉल.wav", "empty.wav", "missing.wav", "notes.docx", "ok.wav (repeated row)"}
    assert "same clip id 'dup'" in problems["dup.mp3"]
    assert "rename" in problems["कॉल.wav"]


def test_import_again_skips_clips_already_imported(tmp_path):
    source = tmp_path / "calls"
    _wav(source / "a.wav")
    (source / "a.txt").write_text("hello", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    assert import_folder(source, manifest, language="en").added == ["a"]
    again = import_folder(source, manifest, language="en")
    assert again.added == [] and again.skipped == ["a"]
    assert len(load_manifest(manifest)) == 1


def test_a_failed_conversion_does_not_stop_the_others(tmp_path, monkeypatch):
    def convert(source, target):
        if source.name == "bad.wav":
            raise ValueError("Could not convert bad.wav")
        shutil.copyfile(source, target)

    monkeypatch.setattr(dataset, "convert_audio", convert)
    for name in ("bad.wav", "good.wav"):
        _wav(tmp_path / "calls" / name)
        (tmp_path / "calls" / name).with_suffix(".txt").write_text("hi", encoding="utf-8")
    result = import_folder(tmp_path / "calls", tmp_path / "manifest.jsonl", language="en")
    assert result.added == ["good"] and result.failed == {"bad.wav": "Could not convert bad.wav"}


def test_folder_without_transcripts_or_with_a_bad_header_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Found no recordings"):
        read_entries(tmp_path)
    (tmp_path / "transcripts.csv").write_text("name,words\na.wav,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'file' and 'reference' columns"):
        read_entries(tmp_path)


def test_import_reads_alternative_transcripts(tmp_path):
    source = tmp_path / "iv"
    _wav(source / "a.wav")
    _wav(source / "b.wav")
    (source / "transcripts.csv").write_text(
        "file,reference,verbatim,language\na.wav,അപ്പോൾ വരാം,അപ്പോ വരാം | അപ്പൊ വരാം,ml\nb.wav,same,same,ml\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "ws" / "manifest.jsonl"
    manifest.parent.mkdir()
    import_folder(source, manifest)
    a, b = load_manifest(manifest)
    assert a.alternatives == ("അപ്പോ വരാം", "അപ്പൊ വരാം") and a.references[0] == "അപ്പോൾ വരാം"
    assert b.alternatives == ()  # an alternative equal to the reference is dropped
    assert '"alternatives"' not in manifest.read_text(encoding="utf-8").splitlines()[1]


def _wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x01\x00" * 1_600)
