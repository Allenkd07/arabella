"""Scores cached transcripts against the references, overall and per language tag."""

from dataclasses import dataclass, field

from evaluation.breakdown import Breakdown, breakdown
from evaluation.dataset import Clip
from evaluation.metrics import ErrorCounts, count_errors
from evaluation.runner import Transcript


@dataclass
class Report:
    label: str
    per_clip: dict[str, ErrorCounts] = field(default_factory=dict)
    per_language: dict[str, ErrorCounts] = field(default_factory=dict)
    overall: ErrorCounts = field(default_factory=ErrorCounts)
    breakdown_per_language: dict[str, Breakdown] = field(default_factory=dict)
    breakdown_overall: Breakdown = field(default_factory=Breakdown)
    missing: list[str] = field(default_factory=list)  # clips with no cached transcript for this label
    stale: list[str] = field(default_factory=list)  # cached transcript is of an older recording of the clip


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
        counts = count_errors(clip.reference, transcript.hypothesis)
        report.per_clip[clip.id] = counts
        report.per_language[clip.language] = report.per_language.get(clip.language, ErrorCounts()) + counts
        report.overall += counts
        why = breakdown(clip.reference, transcript.hypothesis)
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
    return "\n".join(lines)


def render_breakdown(report: Report, clips: list[Clip]) -> str:
    """Why the words were wrong, for one run: edits by kind, then wrong words by the word's language."""
    header = (
        f"{'language':<12}{'words':>6}{'edits':>7}{'number':>8}{'script':>8}{'spacing':>9}{'other script':>14}{'wrong':>7}"
        f"{'English words wrong':>23}{'Indian-language words wrong':>31}"
    )
    lines = [f"Why words were counted wrong: {report.label}", header, "-" * len(header)]

    def row(name: str, b: Breakdown) -> str:
        return (
            f"{name:<12}{b.words:>6}{b.edits:>7}{b.number:>8}{b.script:>8}{b.spacing:>9}{b.other_script:>14}{b.wrong:>7}"
            f"{_share(b.wrong_en, b.words_en):>23}{_share(b.wrong_indic, b.words_indic):>31}"
        )

    for lang in sorted({clip.language for clip in clips}):
        lines.append(row(lang, report.breakdown_per_language.get(lang, Breakdown())))
    lines.append("-" * len(header))
    lines.append(row("overall", report.breakdown_overall))
    if report.breakdown_overall.wrong_number:
        lines.append(f"Numbers wrong: {_share(report.breakdown_overall.wrong_number, report.breakdown_overall.words_number)}")
    return "\n".join(lines)


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} {part / whole:.1%}" if whole else "-"


def _pct(rate: float, denominator: int) -> str:
    return f"{rate:.1%}" if denominator else "-"
