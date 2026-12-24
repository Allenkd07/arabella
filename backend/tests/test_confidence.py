import random

from evaluation.confidence import MIN_CLIPS, compare, likely_range, render_ranges, render_recommendation
from evaluation.dataset import Clip
from evaluation.metrics import ErrorCounts
from evaluation.report import Report


def _report(label: str, edits: list[int], languages: list[str] | None = None) -> Report:
    ids = [f"c{i}" for i in range(len(edits))]
    return Report(
        label,
        per_clip={i: ErrorCounts(word_edits=e, words=10) for i, e in zip(ids, edits)},
        clip_languages=dict(zip(ids, languages or ["hi"] * len(ids))),
    )


def _clips(count: int, languages: list[str] | None = None) -> list[Clip]:
    return [Clip(f"c{i}", f"clips/c{i}.wav", (languages or ["hi"] * count)[i], "x") for i in range(count)]


def _ids(count: int) -> list[str]:
    return [f"c{i}" for i in range(count)]


def test_range_holds_the_score_narrows_with_more_clips_and_needs_enough_of_them():
    edits = [0, 1, 2, 3, 4, 5, 1, 2, 3, 4]
    few, many = (likely_range([ErrorCounts(word_edits=e, words=10) for e in edits * n]) for n in (1, 8))
    assert few[0] < 0.25 < few[1] and many[0] < 0.25 < many[1]
    assert many[1] - many[0] < few[1] - few[0]
    assert likely_range([ErrorCounts(word_edits=1, words=10)] * (MIN_CLIPS - 1)) is None


def test_a_steady_gap_is_sure_even_when_clips_vary_more_than_the_runs_differ():
    hard = [random.Random(1).randint(0, 8) for _ in range(20)]
    result = compare([_report("b", [e + 1 for e in hard]), _report("a", hard)], _ids(20))
    assert result.leader == "a" and result.rivals[0].beaten


def test_a_gap_from_one_clip_is_not_sure():
    result = compare([_report("a", [1] * 20), _report("b", [1] * 19 + [9])], _ids(20))
    assert result.leader == "a" and not result.rivals[0].beaten
    text = render_recommendation("raw", [_report("a", [1] * 20), _report("b", [1] * 19 + [9])], _clips(20))
    assert "not enough clips to be sure" in text


def test_identical_runs_are_not_called_better():
    reports = [_report("a", [2] * 20), _report("b", [2] * 20)]
    assert not compare(reports, _ids(20)).rivals[0].beaten
    assert "no difference between a and b" in render_recommendation("raw", reports, _clips(20))


def test_a_run_named_twice_is_one_run():
    text = render_recommendation("raw", [_report("a", [2] * 20)] * 2, _clips(20))
    assert "only one run to compare" in text


def test_a_run_without_errors_gets_no_range():
    assert likely_range([ErrorCounts(word_edits=0, words=10)] * 20) is None


def test_runs_are_compared_on_shared_clips_and_mostly_missing_runs_left_out():
    result = compare([_report("a", [1] * 20), _report("b", [5] * 19), _report("partial", [0] * 8)], _ids(20))
    assert (result.clips, result.leader, result.left_out) == (19, "a", ["partial"])


def test_recommendation_is_per_language_and_refuses_small_ones():
    languages = ["hi"] * 12 + ["ml"] * 5
    reports = [_report("a", [1] * 17, languages), _report("b", [4] * 17, languages)]
    text = render_recommendation("raw", reports, _clips(17, languages))
    assert "overall (17 clips): use a." in text and "hi (12 clips): use a." in text
    assert "ml (5 clips): not enough clips to compare" in text
    assert "10.0% (no range)" in render_ranges(reports, ["hi", "ml"])


def test_no_clips_scored_does_not_crash():
    empty = [Report("a"), Report("b")]
    assert "not enough clips" in render_recommendation("raw", empty, _clips(3))
    assert "-" in render_ranges(empty, ["hi"])
