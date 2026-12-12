"""Scores cached transcripts against the references, overall and per language tag."""

from dataclasses import dataclass, field

from evaluation.dataset import Clip
from evaluation.metrics import ErrorCounts, count_errors
from evaluation.runner import Transcript


@dataclass
class Report:
    label: str
    per_clip: dict[str, ErrorCounts] = field(default_factory=dict)
    per_language: dict[str, ErrorCounts] = field(default_factory=dict)
    overall: ErrorCounts = field(default_factory=ErrorCounts)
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


def _pct(rate: float, denominator: int) -> str:
    return f"{rate:.1%}" if denominator else "-"
