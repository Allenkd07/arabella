"""How sure a score is, given how few clips it comes from, and which run to pick.

The clips are resampled with replacement many times (a bootstrap over whole clips). The spread of a run's error
rate over the resamples is its likely range. Runs are compared on the same resampled clips, so a hard clip counts
against all of them alike. This treats clips as independent: many clips of one speaker make it look too sure.
"""

import random
from dataclasses import dataclass, field

from evaluation.dataset import Clip
from evaluation.metrics import ErrorCounts
from evaluation.report import Report

RESAMPLES = 5_000
# Share of resamples the leader must win to be called better. Not 95%: the leader is picked after seeing the scores,
# and few clips spread too little. Between two equally good engines, 95% named a winner 12-18% of the time and 99%
# about 4-6% (simulated on 55 real clips, 10-30 at a time).
SURE = 0.99
MIN_CLIPS = 10  # below this the resamples repeat a handful of clips, so their spread means little
MIN_COVERAGE = 0.8  # runs with a transcript of fewer of the clips are not compared


def _resamples(count: int) -> list[list[int]]:
    """The same resamples for the same number of clips every time, so scoring twice prints the same thing."""
    rng = random.Random(0)
    return [rng.choices(range(count), k=count) for _ in range(RESAMPLES)]


def _rates(counts: list[ErrorCounts], resamples: list[list[int]]) -> list[float]:
    edits, words = [c.word_edits for c in counts], [c.words for c in counts]
    rates = []
    for picks in resamples:
        total = sum(words[i] for i in picks)
        rates.append(sum(edits[i] for i in picks) / total if total else 0.0)
    return rates


def _middle(values: list[float], share: float = 0.95) -> tuple[float, float]:
    ordered = sorted(values)
    cut = int(len(ordered) * (1 - share) / 2)
    return ordered[cut], ordered[-1 - cut]


def likely_range(counts: list[ErrorCounts]) -> tuple[float, float] | None:
    """The range the word error rate falls in for 95% of resamples. None with too few clips to say, or no errors:
    resampling perfect clips only gives perfect clips, which would read as certainty."""
    if len(counts) < MIN_CLIPS or not any(c.word_edits for c in counts):
        return None
    return _middle(_rates(counts, _resamples(len(counts))))


@dataclass(frozen=True)
class Rival:
    """A run compared with the leader."""

    label: str
    gap: float  # how much higher its error rate is than the leader's
    leader_wins: float  # share of resamples in which the leader has the lower error rate

    @property
    def beaten(self) -> bool:
        return self.leader_wins >= SURE


@dataclass(frozen=True)
class Comparison:
    clips: int  # clips every compared run has a transcript of
    leader: str = ""
    rivals: list[Rival] = field(default_factory=list)  # closest first
    left_out: list[str] = field(default_factory=list)  # runs with too few of the clips


def compare(reports: list[Report], clip_ids: list[str]) -> Comparison:
    """Compares runs on the clips they all have. leader is empty when there are too few clips or runs to compare."""
    reports = list({r.label: r for r in reports}.values())  # a run named twice is one run
    transcribed = [c for c in clip_ids if any(c in r.per_clip for r in reports)]
    kept = [r for r in reports if sum(c in r.per_clip for c in transcribed) >= MIN_COVERAGE * len(transcribed)]
    left_out = [r.label for r in reports if r not in kept]
    shared = [c for c in transcribed if all(c in r.per_clip for r in kept)]
    if len(kept) < 2 or len(shared) < MIN_CLIPS:
        return Comparison(len(shared), left_out=left_out)
    wer = {r.label: sum((r.per_clip[c] for c in shared), ErrorCounts()).wer for r in kept}
    resamples = _resamples(len(shared))
    rates = {r.label: _rates([r.per_clip[c] for c in shared], resamples) for r in kept}
    leader = min(wer, key=wer.__getitem__)
    rivals = []
    for label in wer:
        if label != leader:
            gaps = [theirs - best for theirs, best in zip(rates[label], rates[leader])]
            rivals.append(Rival(label, wer[label] - wer[leader], sum(g > 0 for g in gaps) / len(gaps)))
    return Comparison(len(shared), leader, sorted(rivals, key=lambda r: r.leader_wins), left_out)


def render_ranges(reports: list[Report], languages: list[str]) -> str:
    """One row per run: its word error rate and likely range, overall and per language."""
    columns = ["overall", *languages] if len(languages) > 1 else ["overall"]
    width = max(len(r.label) for r in reports)
    header = f"{'run':<{width}}" + "".join(f"  {c:>22}" for c in columns)
    lines = ["How sure: word error rate and its likely range (95%) on other clips like these", header, "-" * len(header)]
    for report in reports:
        cells = [_range_cell(_counts(report, None if c == "overall" else c)) for c in columns]
        lines.append(f"{report.label:<{width}}" + "".join(f"  {cell:>22}" for cell in cells))
    lines.append(f"no range: fewer than {MIN_CLIPS} clips, or no errors to judge from. Clips that share a speaker make ranges look narrower than they are.")
    return "\n".join(lines)


def _counts(report: Report, language: str | None) -> list[ErrorCounts]:
    return [c for clip_id, c in report.per_clip.items() if language in (None, report.clip_languages[clip_id])]


def _range_cell(counts: list[ErrorCounts]) -> str:
    if not counts:
        return "-"
    wer = f"{sum(counts, ErrorCounts()).wer:.1%}"
    likely = likely_range(counts)
    return f"{wer} ({likely[0]:.0%} to {likely[1]:.0%})" if likely else f"{wer} (no range)"


def render_recommendation(title: str, reports: list[Report], clips: list[Clip]) -> str:
    """Which run makes the fewest errors, overall and per language, or that the clips can't tell."""
    lines = [f"Recommendation, {title}"]
    languages = sorted({c.language for c in clips})
    for name in ["overall", *languages] if len(languages) > 1 else ["overall"]:
        result = compare(reports, [c.id for c in clips if name in ("overall", c.language)])
        lines += [f"  {name} ({result.clips} clips): {_verdict(result)}"]
        if result.left_out:
            lines.append(f"    not compared, too few of the clips transcribed: {', '.join(result.left_out)}")
    return "\n".join(lines)


def _verdict(result: Comparison) -> str:
    if not result.leader:
        return f"not enough clips to compare (needs {MIN_CLIPS})" if result.clips < MIN_CLIPS else "only one run to compare"
    close = [r for r in result.rivals if not r.beaten]
    beaten = [r for r in result.rivals if r.beaten]
    if not close:
        nearest = min(beaten, key=lambda r: r.gap)
        return f"use {result.leader}. Fewest errors, {_points(nearest.gap)} ahead of the next, {nearest.label}."
    if not any(r.gap for r in close):
        same = ", ".join(r.label for r in close)
        text = f"no difference between {result.leader} and {same}."
        return text + (f" Clearly worse: {', '.join(r.label for r in beaten)}." if beaten else "")
    text = f"not enough clips to be sure. {result.leader} has the fewest errors, but can't be told apart from " + ", ".join(
        f"{r.label} ({_points(r.gap)} behind)" for r in close
    ) + "."
    return text + (f" Clearly worse: {', '.join(r.label for r in beaten)}." if beaten else "")


def _points(gap: float) -> str:
    return f"{gap * 100:.1f} points"
