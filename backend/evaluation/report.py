"""Scores cached transcripts against the references, overall and per language tag."""

import statistics
from dataclasses import dataclass, field

from evaluation.breakdown import Breakdown, breakdown
from evaluation.dataset import Clip
from evaluation.lattice import best_reference_text
from evaluation.metrics import ErrorCounts, count_errors
from evaluation.runner import Transcript


@dataclass
class Report:
    label: str
    per_clip: dict[str, ErrorCounts] = field(default_factory=dict)
    clip_languages: dict[str, str] = field(default_factory=dict)  # language tag of each scored clip
    per_language: dict[str, ErrorCounts] = field(default_factory=dict)
    overall: ErrorCounts = field(default_factory=ErrorCounts)
    breakdown_per_language: dict[str, Breakdown] = field(default_factory=dict)
    breakdown_overall: Breakdown = field(default_factory=Breakdown)
    missing: list[str] = field(default_factory=list)  # clips with no cached transcript for this label
    stale: list[str] = field(default_factory=list)  # cached transcript is of an older recording of the clip
    unfinished: list[str] = field(default_factory=list)  # clips whose text ends in an interim the engine never finalized


def best_reference(clip: Clip, hypothesis: str) -> str:
    """What the hypothesis is scored against: the clip's reference, an alternative, or the cheapest word-by-word
    mix of them (evaluation/lattice.py); the reference itself on a tie."""
    return best_reference_text(clip.references, hypothesis)


def score(
    label: str, clips: list[Clip], transcripts: dict[str, Transcript], audio_hashes: dict[str, str]
) -> Report:
    """audio_hashes maps clip id to the hash of its current audio; transcripts of older audio are not scored."""
    report = Report(label=label)
    for clip in clips:
        transcript = transcripts.get(clip.id)
        if transcript is None:
            report.missing.append(clip.id)
            continue
        if transcript.audio_sha256 != audio_hashes.get(clip.id):
            report.stale.append(clip.id)
            continue
        if transcript.unfinished_interim:
            report.unfinished.append(clip.id)
        reference = best_reference(clip, transcript.delivered)
        counts = count_errors(reference, transcript.delivered)
        report.per_clip[clip.id] = counts
        report.clip_languages[clip.id] = clip.language
        report.per_language[clip.language] = report.per_language.get(clip.language, ErrorCounts()) + counts
        report.overall += counts
        why = breakdown(reference, transcript.delivered)
        report.breakdown_per_language[clip.language] = report.breakdown_per_language.get(clip.language, Breakdown()) + why
        report.breakdown_overall += why
    return report


def render(reports: list[Report], clips: list[Clip]) -> str:
    """A plain-text table: one row per language tag plus overall, one WER/CER column pair per run label."""
    languages = sorted({clip.language for clip in clips})
    clip_counts = {lang: sum(clip.language == lang for clip in clips) for lang in languages}
    widths = [max(20, len(r.label)) for r in reports]  # a column per run, wide enough for its full label
    header = f"{'language':<12}{'clips':>6}" + "".join(f"  {r.label:>{w}}" for r, w in zip(reports, widths))
    sub = " " * 18 + "".join(f"  {'WER':>{w - 11}} {'CER':>10}" for w in widths)
    lines = [header, sub, "-" * len(header)]

    def row(name: str, count: int, pick) -> str:
        cells = ""
        for report, width in zip(reports, widths):
            counts = pick(report)
            cells += f"  {_pct(counts.wer, counts.words):>{width - 11}} {_pct(counts.cer, counts.chars):>10}"
        return f"{name:<12}{count:>6}{cells}"

    for lang in languages:
        lines.append(row(lang, clip_counts[lang], lambda r, lang=lang: r.per_language.get(lang, ErrorCounts())))
    lines.append("-" * len(header))
    lines.append(row("overall", len(clips), lambda r: r.overall))
    for report in reports:
        if report.missing:
            lines.append(f"{report.label}: no transcript for {len(report.missing)} clip(s): {', '.join(report.missing)}")
        if report.stale:
            lines.append(
                f"{report.label}: {len(report.stale)} clip(s) re-recorded since transcribed, not scored "
                f"(run again to update): {', '.join(report.stale)}"
            )
        if report.unfinished:
            lines.append(
                f"{report.label}: {len(report.unfinished)} clip(s) end in text the engine never finalized, scored as "
                f"the app shows it: {', '.join(report.unfinished)}"
            )
    return "\n".join(lines)


def render_breakdown(report: Report, clips: list[Clip]) -> str:
    """Why the words were wrong, for one run: edits by kind, then wrong words by the word's language."""
    header = (
        f"{'language':<12}{'words':>6}{'edits':>7}{'number':>8}{'script':>8}{'spelling':>10}{'spacing':>9}{'other script':>14}"
        f"{'wrong':>7}"
        f"{'English words wrong':>23}{'Indian-language words wrong':>31}"
    )
    lines = [f"Why words were counted wrong: {report.label}", header, "-" * len(header)]

    def row(name: str, b: Breakdown) -> str:
        return (
            f"{name:<12}{b.words:>6}{b.edits:>7}{b.number:>8}{b.script:>8}{b.spelling:>10}{b.spacing:>9}{b.other_script:>14}"
            f"{b.wrong:>7}"
            f"{_share(b.wrong_en, b.words_en):>23}{_share(b.wrong_indic, b.words_indic):>31}"
        )

    for lang in sorted({clip.language for clip in clips}):
        lines.append(row(lang, report.breakdown_per_language.get(lang, Breakdown())))
    lines.append("-" * len(header))
    lines.append(row("overall", report.breakdown_overall))
    if report.breakdown_overall.wrong_number:
        lines.append(f"Numbers wrong: {_share(report.breakdown_overall.wrong_number, report.breakdown_overall.words_number)}")
    return "\n".join(lines)


# ₹ per audio minute, excluding GST, by engine (the run label's first word). Gemini's price for live transcription
# is not listed here: pass --price gemini=<₹ per minute> to include it.
PRICES_INR_PER_MIN = {
    "sarvam": 0.49,  # pay as you go, billed per second; docs.sarvam.ai/api-reference-docs/pricing (2026-12)
    "whisper": 0.0,  # runs on your own machine
}


@dataclass(frozen=True)
class SpeedCost:
    label: str
    wer: float
    clips: int
    audio_seconds: float
    fast_audio_seconds: float  # audio of the clips run with --fast, whose session time is processing time
    fast_seconds: float
    finish_delays: list[float]  # seconds from end of audio to last text, in real-time runs (as a live user waits)
    inr_per_min: float | None

    @property
    def inr_total(self) -> float | None:
        return None if self.inr_per_min is None else self.inr_per_min * self.audio_seconds / 60


def speed_cost(
    report: Report, transcripts: dict[str, Transcript], durations: dict[str, float], prices: dict[str, float]
) -> SpeedCost:
    """Speed and cost of the clips scored in report. prices: engine name or full run label -> ₹ per minute.
    Each clip is priced by the run it came from, so a routed report mixing runs gets their average price."""
    scored = [transcripts[clip_id] for clip_id in report.per_clip]
    fast = [t for t in scored if t.realtime is False]
    audio_seconds = sum(durations[t.clip_id] for t in scored)
    clip_prices = [prices.get(t.label, prices.get(t.label.split("-")[0])) for t in scored]
    if None in clip_prices:
        inr_per_min = None
    elif audio_seconds:
        inr_per_min = sum(p * durations[t.clip_id] for p, t in zip(clip_prices, scored)) / audio_seconds
    else:
        inr_per_min = clip_prices[0] if clip_prices else None
    return SpeedCost(
        label=report.label,
        wer=report.overall.wer,
        clips=len(scored),
        audio_seconds=audio_seconds,
        fast_audio_seconds=sum(durations[t.clip_id] for t in fast),
        fast_seconds=sum(t.seconds for t in fast),
        # In --fast runs all audio arrives at once, so the delay is processing time, not what a live user waits.
        finish_delays=[t.finish_seconds for t in scored if t.realtime and t.finish_seconds is not None],
        inr_per_min=inr_per_min,
    )


def render_speed_cost(rows: list[SpeedCost]) -> str:
    """One row per run: overall WER next to processing speed, waiting time after speech and price."""
    widths = max([len(r.label) for r in rows] + [20])
    header = (
        f"{'run':<{widths}}  {'WER':>6}  {'audio':>7}  {'processing per audio min':>24}"
        f"  {'wait after speech (median / max)':>32}  {'₹/min':>6}  {'₹ this run':>10}"
    )
    lines = ["Speed and cost", header, "-" * len(header)]
    for r in rows:
        processing = f"{r.fast_seconds / r.fast_audio_seconds * 60:.0f} s" if r.fast_audio_seconds else "-"
        if r.finish_delays:
            wait = f"{statistics.median(r.finish_delays):.1f} s / {max(r.finish_delays):.1f} s"
        else:
            wait = "-"
        price = "-" if r.inr_per_min is None else f"{r.inr_per_min:.2f}"
        total = "-" if r.inr_total is None else f"{r.inr_total:.2f}"
        lines.append(
            f"{r.label:<{widths}}  {r.wer:>6.1%}  {r.audio_seconds / 60:>5.1f} m  {processing:>24}"
            f"  {wait:>32}  {price:>6}  {total:>10}"
        )
    lines.append(
        "processing: from runs with --fast. wait: from runs without --fast (audio paced like a live mic), "
        "recorded since 2026-12-19; run again with --force to measure older runs. "
        "₹: excluding GST; --price ENGINE=₹ to set one."
    )
    return "\n".join(lines)


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} {part / whole:.1%}" if whole else "-"


def _pct(rate: float, denominator: int) -> str:
    return f"{rate:.1%}" if denominator else "-"
