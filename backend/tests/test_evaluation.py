import asyncio
import json
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from app.stt.base import SpeechToTextError, SpeechToTextProvider, SpeechToTextSession, TranscriptEvent
from evaluation import runner
from evaluation.dataset import Clip, add_clip, load_manifest, read_pcm
from evaluation.metrics import count_errors, edit_distance, normalize
from evaluation.report import render, score


def test_normalize_drops_punctuation_and_danda_but_keeps_matras():
    assert normalize("नमस्ते, दुनिया।  Hello!") == "नमस्ते दुनिया hello"
    assert normalize("മലയാളം.") == "മലയാളം"


def test_normalize_treats_composed_and_decomposed_text_as_equal():
    composed, decomposed = "क़", "क़"  # क़ written two ways
    assert normalize(composed) == normalize(decomposed)


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_count_errors_wer_and_cer():
    counts = count_errors("kal meeting hai", "kal meting hai bro")
    assert (counts.word_edits, counts.words) == (2, 3)  # one substitution, one insertion
    assert counts.wer == pytest.approx(2 / 3)
    assert (counts.char_edits, counts.chars) == (4, 13)  # missing "e" + inserted "bro"


def test_score_is_corpus_level_and_grouped_by_language():
    clips = [
        Clip(id="a", audio="clips/a.wav", language="hi-en", reference="one two three four"),
        Clip(id="b", audio="clips/b.wav", language="hi-en", reference="five six"),
        Clip(id="c", audio="clips/c.wav", language="ml", reference="ഒന്ന്"),
    ]
    transcripts = {
        "a": _transcript("a", "one two three four"),
        "b": _transcript("b", "five"),
    }
    report = score("run", clips, transcripts, {"a": "", "b": "", "c": ""})
    assert report.per_language["hi-en"].wer == pytest.approx(1 / 6)  # 1 error over 6 words, not mean(0, 0.5)
    assert report.missing == ["c"]
    table = render([report], clips)
    assert "hi-en" in table and "16.7%" in table and "no transcript for 1 clip(s): c" in table


def test_load_manifest_rejects_duplicates(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    entry = {"id": "x", "audio": "clips/x.wav", "language": "en", "reference": "hi"}
    manifest.write_text(json.dumps(entry) + "\n" + json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(manifest)


def test_read_pcm_rejects_wrong_format(tmp_path):
    path = tmp_path / "stereo.wav"
    _write_wav(path, rate=44_100, channels=2)
    with pytest.raises(ValueError, match="expected 16000 Hz mono 16-bit"):
        read_pcm(path)


class ScriptedSession(SpeechToTextSession):
    """Emits an interim then a final for every 5 chunks received."""

    def __init__(self) -> None:
        self.chunks = 0
        self._queue: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()

    async def send_audio(self, pcm: bytes) -> None:
        self.chunks += 1
        if self.chunks % 5 == 0:
            n = self.chunks // 5
            await self._queue.put(TranscriptEvent(type="interim", text=f"word{n}"))
            await self._queue.put(TranscriptEvent(type="final", text=f"word{n}", language="en"))

    async def end_audio(self) -> None:
        await self._queue.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while (event := await self._queue.get()) is not None:
            yield event


class ScriptedProvider(SpeechToTextProvider):
    def __init__(self) -> None:
        self.sessions = 0

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[ScriptedSession]:
        self.sessions += 1
        yield ScriptedSession()


def test_run_transcribes_then_serves_from_cache(tmp_path):
    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    _write_wav(data_dir / "clips" / "a.wav", frames=16_000)  # 1 s = 10 chunks -> 2 finals
    clips = [Clip(id="a", audio="clips/a.wav", language="en", reference="word1 word2")]
    provider = ScriptedProvider()

    first = asyncio.run(
        runner.run(provider, clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False)
    )
    assert first[0].hypothesis == "word1 word2"
    assert [s.language for s in first[0].segments] == ["en", "en"]

    statuses = []
    second = asyncio.run(
        runner.run(
            provider, clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False,
            on_progress=lambda clip_id, status: statuses.append(status),
        )
    )
    assert statuses == ["cached"] and provider.sessions == 1
    assert second[0] == first[0]


def test_run_retranscribes_when_audio_changes(tmp_path):
    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    _write_wav(data_dir / "clips" / "a.wav", frames=8_000)
    clips = [Clip(id="a", audio="clips/a.wav", language="en", reference="word1")]
    provider = ScriptedProvider()
    asyncio.run(runner.run(provider, clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False))
    _write_wav(data_dir / "clips" / "a.wav", frames=16_000)
    result = asyncio.run(
        runner.run(provider, clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False)
    )
    assert provider.sessions == 2 and result[0].hypothesis == "word1 word2"


def test_score_skips_transcripts_of_older_recordings():
    clips = [Clip(id="a", audio="clips/a.wav", language="en", reference="hello")]
    report = score("run", clips, {"a": _transcript("a", "hello")}, {"a": "newer-audio"})
    assert report.stale == ["a"] and report.overall.words == 0
    assert "re-recorded since transcribed" in render([report], clips)


class EarlyEndSession(ScriptedSession):
    """The provider closes the session after the first final, as if it dropped mid-clip."""

    async def send_audio(self, pcm: bytes) -> None:
        await super().send_audio(pcm)
        if self.chunks == 5:
            await self._queue.put(None)


class EarlyEndProvider(SpeechToTextProvider):
    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[EarlyEndSession]:
        yield EarlyEndSession()


def test_run_does_not_cache_a_session_that_ended_early(tmp_path):
    data_dir, results_dir = tmp_path / "data", tmp_path / "results"
    _write_wav(data_dir / "clips" / "a.wav", frames=32_000)  # 20 chunks; the session ends after 5
    clips = [Clip(id="a", audio="clips/a.wav", language="en", reference="word1 word2 word3 word4")]
    with pytest.raises(SpeechToTextError, match="before the clip finished"):
        asyncio.run(
            runner.run(EarlyEndProvider(), clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False)
        )
    assert not runner.result_path("fake", "a", results_dir).exists()


class _FailOnClips(SpeechToTextProvider):
    """Ends the session early (a failure) for the clips whose turn numbers are in fail, else works."""

    def __init__(self, fail: set[int]) -> None:
        self.fail, self.sessions = fail, 0

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[SpeechToTextSession]:
        self.sessions += 1
        yield EarlyEndSession() if self.sessions in self.fail else ScriptedSession()


def _three_clips(tmp_path):
    data_dir = tmp_path / "data"
    for name in "abc":
        _write_wav(data_dir / "clips" / f"{name}.wav", frames=32_000)
    return data_dir, [Clip(id=n, audio=f"clips/{n}.wav", language="en", reference="x") for n in "abc"]


def test_a_failed_clip_is_skipped_and_named_and_the_rest_are_cached(tmp_path):
    data_dir, clips = _three_clips(tmp_path)
    results_dir = tmp_path / "results"
    seen = []
    with pytest.raises(SpeechToTextError, match=r"1 clip\(s\) failed \(b\)"):
        asyncio.run(runner.run(
            _FailOnClips({2}), clips, label="fake", data_dir=data_dir, results_dir=results_dir, realtime=False,
            on_progress=lambda clip_id, status: seen.append((clip_id, status.split(":")[0])),
        ))
    assert seen == [("a", "transcribed"), ("b", "failed"), ("c", "transcribed")]
    assert [runner.result_path("fake", n, results_dir).exists() for n in "abc"] == [True, False, True]


def test_failures_in_a_row_stop_the_run(tmp_path):
    data_dir, clips = _three_clips(tmp_path)
    provider = _FailOnClips({1, 2})
    with pytest.raises(SpeechToTextError, match="2 clips in a row failed"):
        asyncio.run(runner.run(
            provider, clips, label="fake", data_dir=data_dir, results_dir=tmp_path / "results", realtime=False
        ))
    assert provider.sessions == 2  # clip c was never tried


def test_run_label_cannot_escape_the_results_directory(tmp_path):
    with pytest.raises(ValueError, match="Run label"):
        runner.result_path("../outside", "a", tmp_path)


def test_add_clip_reports_missing_and_unreadable_recordings(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    with pytest.raises(ValueError, match="Recording not found"):
        add_clip(tmp_path / "nope.m4a", clip_id="a", language="en", reference="hi", manifest=manifest)
    garbage = tmp_path / "garbage.m4a"
    garbage.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="Could not convert"):
        add_clip(garbage, clip_id="a", language="en", reference="hi", manifest=manifest)
    assert not (tmp_path / "clips" / "a.wav").exists() and load_manifest(manifest) == []


def _transcript(clip_id: str, text: str) -> runner.Transcript:
    return runner.Transcript(
        clip_id=clip_id, audio_sha256="", label="run", hypothesis=text, segments=[], unfinished_interim="", seconds=0
    )


def _write_wav(path, *, rate=16_000, channels=1, frames=1_600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x01\x00" * frames * channels)


def test_normalize_ignores_nukta_and_chandrabindu_spelling_variants():
    assert normalize("ज़्यादा माँ") == normalize("ज्यादा मां")


def test_postprocessed_transcript_is_rewritten_segment_by_segment():
    from evaluation.__main__ import _postprocessed

    transcript = runner.Transcript(
        clip_id="c", audio_sha256="h", label="l", hypothesis="unused",
        segments=[runner.Segment("Kal meeting hai.", None), runner.Segment("मैंने ऑर्डर कैंसिल किया", None)],
        unfinished_interim="", seconds=1.0,
    )
    assert _postprocessed(transcript, "mixed").hypothesis == "कल meeting है. मैंने order cancel किया"


def test_text_left_unfinished_is_scored_and_cleaned_like_the_app_shows_it():
    from dataclasses import replace

    from evaluation.__main__ import _postprocessed

    clips = [Clip(id="a", audio="a.wav", language="hi-en", reference="कल meeting है")]
    blank = replace(_transcript("a", ""), unfinished_interim="कल मीटिंग है")
    assert blank.delivered == "कल मीटिंग है"
    report = score("run", clips, {"a": blank}, {"a": ""})
    assert report.unfinished == ["a"] and report.overall.word_edits == 1
    assert "1 clip(s) end in text the engine never finalized" in render([report], clips)

    cleaned = _postprocessed(replace(blank, segments=[runner.Segment("Kal", None)]), "mixed")
    assert cleaned.delivered == "कल कल meeting है"


def test_a_clip_is_scored_against_its_closest_reference():
    from evaluation.report import best_reference

    clip = Clip(id="a", audio="a.wav", language="ml", reference="അപ്പോൾ നമുക്ക് പോകാം", alternatives=("അപ്പോ നമുക്ക് പോകാം",))
    assert best_reference(clip, "അപ്പോ നമുക്ക് പോകാം") == "അപ്പോ നമുക്ക് പോകാം"
    assert best_reference(clip, "അപ്പോൾ നമുക്ക്") == clip.reference
    report = score("run", [clip], {"a": _transcript("a", "അപ്പോ നമുക്ക് പോകാം")}, {"a": ""})
    assert report.overall.word_edits == 0


def test_each_stretch_is_scored_against_the_closest_transcript_word_by_word():
    from evaluation.report import best_reference

    clip = Clip(
        id="a", audio="a.wav", language="ml",
        reference="അപ്പോൾ ഞങ്ങൾക്കൊരു ഓഡർ കൊണ്ടുത്തരണം ഇല്ലെങ്കിൽ പോകും",
        alternatives=("അപ്പോ ഞങ്ങക്കൊരു ഓഡർ കൊണ്ട് തരണം ഇല്ലെങ്കി പോകും",),
    )
    # Follows the reference in its first word and the verbatim alternative everywhere else.
    hypothesis = "അപ്പോൾ ഞങ്ങക്കൊരു ഓഡർ കൊണ്ട് തരണം ഇല്ലെങ്കി പോകും"
    assert count_errors(clip.reference, hypothesis).word_edits == 4
    assert count_errors(clip.alternatives[0], hypothesis).word_edits == 1
    assert best_reference(clip, hypothesis) == hypothesis  # the mix: no edits
    assert score("run", [clip], {"a": _transcript("a", hypothesis)}, {"a": ""}).overall.word_edits == 0
    # A whole transcript is used as written when it is the closest; the reference wins ties.
    assert best_reference(clip, clip.alternatives[0] + ".") == clip.alternatives[0]
    assert best_reference(clip, "പോകും") == clip.reference


def test_a_differing_stretch_stays_whole_and_insertions_join_a_slot():
    from evaluation.lattice import cheapest_path, lattice

    slots = lattice("a bc d".split(), ["a b c d".split(), "a bc d e".split()])
    assert slots == [[("a",)], [("bc",), ("b", "c")], [("d",), ("d", "e")]]
    # Half of a split word plus the joined word is not a correct transcript.
    assert cheapest_path(["a bc d", "a b c d"], "a bc c d") == ["a", "bc", "d"]
    # Neighbouring swaps of spelling variants are separate slots; swaps of unrelated words stay together.
    assert lattice("അപ്പോൾ ഞങ്ങൾക്കൊരു ഓഡർ".split(), ["അപ്പോ ഞങ്ങക്കൊരു ഓഡർ".split()]) == [
        [("അപ്പോൾ",), ("അപ്പോ",)], [("ഞങ്ങൾക്കൊരു",), ("ഞങ്ങക്കൊരു",)], [("ഓഡർ",)]
    ]
    assert lattice("a b c".split(), ["x y c".split()]) == [[("a", "b"), ("x", "y")], [("c",)]]
    # A split next to a swap stays one slot, however the alignment pairs the words (IndicVoices iv-ml-03).
    reference, verbatim = "ഓഡർ കൊണ്ടുത്തരണം ഇല്ലെങ്കിൽ നിങ്ങളിത്", "ഓഡർ കൊണ്ട് തരണം ഇല്ലെങ്കി നിങ്ങളിത്"
    assert lattice(reference.split(), [verbatim.split()])[1] == [
        ("കൊണ്ടുത്തരണം", "ഇല്ലെങ്കിൽ"), ("കൊണ്ട്", "തരണം", "ഇല്ലെങ്കി")
    ]
    hypothesis = "ഓഡർ കൊണ്ട് തരണം ഇല്ലെങ്കിൽ നിങ്ങളിത്"
    assert " ".join(cheapest_path([reference, verbatim], hypothesis)) in (reference, verbatim)
    # A split early and a join later: plain alignment would pair every word with its neighbour.
    reference, verbatim = "ഓഡർ കൊണ്ടുത്തരണം ഇല്ലെങ്കിൽ നിങ്ങളിത് റീഫണ്ട് ചെയ്യണം", "ഓഡർ കൊണ്ട് തരണം ഇല്ലെങ്കി നിങ്ങളിത് റീഫണ്ടീയ്യണം"
    assert [len(slot[0]) for slot in lattice(reference.split(), [verbatim.split()])] == [1, 2, 1, 2]
    assert lattice([], [["x"], []]) == [[(), ("x",)]]
    assert cheapest_path(["", "x"], "x") == ["x"]
    assert lattice("a b".split(), ["z a b".split()]) == [[("a",), ("z", "a")], [("b",)]]  # leading insertion


def test_speed_cost_uses_scored_clips_fast_runs_and_prices():
    from dataclasses import replace

    from evaluation.report import render_speed_cost, speed_cost

    clips = [
        Clip(id="a", audio="clips/a.wav", language="en", reference="hello world"),
        Clip(id="b", audio="clips/b.wav", language="en", reference="good morning"),
        Clip(id="c", audio="clips/c.wav", language="en", reference="not scored"),
    ]
    label = "sarvam-saaras-v4-transcribe"
    a = replace(_transcript("a", "hello world"), label=label, seconds=15, realtime=False, finish_seconds=1.0)
    b = replace(_transcript("b", "good evening"), label=label, seconds=40, realtime=True, finish_seconds=3.0)
    transcripts = {"a": a, "b": b}
    report = score(label, clips, transcripts, {"a": "", "b": ""})
    durations = {"a": 30.0, "b": 30.0, "c": 600.0}
    row = speed_cost(report, transcripts, durations, {"sarvam": 0.5})
    assert (row.clips, row.audio_seconds, row.fast_audio_seconds, row.fast_seconds) == (2, 60.0, 30.0, 15)
    assert row.finish_delays == [3.0]  # only the real-time run: a --fast run's delay is processing time
    assert row.inr_total == 0.5 and row.wer == 0.25
    text = render_speed_cost([row])
    assert "30 s" in text and "3.0 s / 3.0 s" in text and "0.50" in text  # 15 s per 30 s of audio = 30 s/min
    # A full label beats the engine's price; an unknown engine has none.
    assert speed_cost(report, transcripts, durations, {"sarvam": 0.5, report.label: 0.1}).inr_per_min == 0.1
    assert speed_cost(report, transcripts, durations, {}).inr_total is None
    # A routed report mixing runs: each clip is priced by the run it came from.
    mixed = {"a": a, "b": replace(b, label="whisper-large-v3-int8")}
    routed = score("route-1", clips, mixed, {"a": "", "b": ""})
    assert speed_cost(routed, mixed, durations, {"sarvam": 0.5, "whisper": 0.0}).inr_per_min == 0.25
    assert speed_cost(routed, mixed, durations, {"sarvam": 0.5}).inr_per_min is None  # whisper unpriced


def test_route_simulation_takes_the_first_run_with_a_usable_transcript():
    from dataclasses import replace

    from evaluation.__main__ import clip_language_codes
    from evaluation.routing import parse, simulate

    clips = [
        Clip(id="h", audio="h.wav", language="hi", reference="x"),
        Clip(id="m", audio="m.wav", language="ml", reference="x"),
        Clip(id="c", audio="c.wav", language="hi-en", reference="x"),
        Clip(id="s", audio="s.wav", language="hi", reference="x"),
    ]
    cache = {
        ("b", "h"): replace(_transcript("h", "from b"), label="b"),
        ("a", "m"): replace(_transcript("m", "from a"), label="a"),
        ("b", "m"): replace(_transcript("m", "from b"), label="b"),
        ("c", "c"): replace(_transcript("c", "from c"), label="c"),
        ("a", "s"): replace(_transcript("s", "old"), label="a", audio_sha256="old"),
    }
    routes = parse("hi=a>b, *=a>c")
    routed = simulate(routes, clips, {c.id: "" for c in clips}, lambda label, clip_id: cache.get((label, clip_id)), clip_language_codes)
    assert routed.transcripts["h"].hypothesis == "from b"  # a failed on it: falls back to b
    assert routed.transcripts["m"].hypothesis == "from a"  # ml has no route of its own: "*"
    assert routed.transcripts["c"].hypothesis == "from c"  # code-switched tag: no hint, "*"
    assert "s" not in routed.transcripts  # a's transcript is of an older recording and b has none
    assert routed.used == {"b": 1, "a": 1, "c": 1} and routed.fallbacks == ["h", "c"]
    with pytest.raises(ValueError, match="--route"):
        parse("hi=a")  # no default route


def test_price_argument():
    import argparse

    from evaluation.__main__ import _price

    assert _price("gemini=0.25") == ("gemini", 0.25)
    for bad in ("gemini", "=1", "gemini=abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            _price(bad)
