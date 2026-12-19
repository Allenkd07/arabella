import pytest

from evaluation.breakdown import Breakdown, WordError, breakdown, explain, word_language
from evaluation.dataset import Clip
from evaluation.metrics import align, count_errors, edit_distance
from evaluation.report import render_breakdown, score
from evaluation.runner import Transcript


def test_align_non_matches_equal_edit_distance():
    ref, hyp = "a b c d e".split(), "a x c e f g".split()
    pairs = align(ref, hyp)
    non_matches = [(i, j) for i, j in pairs if i is None or j is None or ref[i] != hyp[j]]
    assert len(non_matches) == edit_distance(ref, hyp)
    assert [i for i, _ in pairs if i is not None] == list(range(len(ref)))
    assert [j for _, j in pairs if j is not None] == list(range(len(hyp)))


def test_number_and_script_variants_are_format_not_wrong():
    reference = "कल meeting है at 5 pm please सब लोग time पे आना"
    hypothesis = "kal meeting hai at 5:00 p.m. please sab log time pe aana"
    b = breakdown(reference, hypothesis)
    assert (b.number, b.script, b.spacing, b.wrong) == (3, 6, 0, 0)
    assert b.edits == count_errors(reference, hypothesis).word_edits


def test_devanagari_english_word_is_a_script_variant():
    b = breakdown("मैंने order cancel कर दिया", "मैंने ऑर्डर कैंसिल कर दिया")
    assert (b.script, b.wrong) == (2, 0)


def test_joined_or_split_words_are_spacing():
    b, errors = explain("अम्मा मीनकरी बनाई", "अम्मा मीन करी बनाई")
    assert (b.spacing, b.wrong) == (2, 0)
    assert errors == [WordError("spacing", "मीनकरी", "मीन करी")]


@pytest.mark.parametrize(
    ("reference", "hypothesis"),
    [
        ("കുട എടുക്കാൻ മറക്കരുത്", "കുടയെടുക്കാൻ മറക്കരുത്"),  # glide inserted
        ("എനിക്ക് ഒരു ചായ", "എനിക്കൊരു ചായ"),  # virama dropped, vowel becomes a sign
        ("അവൻ ഇവിടെ ഉണ്ട്", "അവനിവിടെ ഉണ്ട്"),  # chillu becomes a full consonant
    ],
)
def test_malayalam_sandhi_joins_are_spacing(reference, hypothesis):
    b, errors = explain(reference, hypothesis)
    assert (b.spacing, b.wrong) == (2, 0)
    assert [e.kind for e in errors] == ["spacing"]


def test_a_different_malayalam_word_next_to_a_join_is_still_wrong():
    b = breakdown("കുട എടുക്കാൻ", "കാർ എടുക്കാൻ")
    assert (b.spacing, b.wrong) == (0, 1)


def test_number_words_read_on_one_side_only_never_make_a_negative_bucket():
    b = breakdown("two thousand people", "two thousands people")
    assert (b.edits, b.number, b.wrong) == (1, 0, 1)
    b = breakdown("leaves at 7 30", "leaves at seven thirty")
    assert (b.edits, b.number, b.wrong) == (2, 2, 0)


def test_spacing_next_to_a_wrong_word_is_split_out():
    b, errors = explain("മീൻകറിയും ചോറും", "മീൻ കറിയും ചായയും")
    assert (b.spacing, b.wrong) == (2, 1)
    assert errors == [WordError("spacing", "മീൻകറിയും", "മീൻ കറിയും"), WordError("wrong", "ചോറും", "ചായയും")]


def test_wrong_words_are_split_by_the_language_they_are_written_in():
    b, errors = explain("आज traffic बहुत था", "आज trafic बहुत")
    assert (b.wrong, b.wrong_en, b.wrong_indic) == (2, 1, 1)
    assert (b.words_en, b.words_indic) == (1, 3)
    assert errors == [WordError("wrong", "traffic", "trafic"), WordError("wrong", "था", "")]


def test_english_words_are_english_even_when_they_spell_a_hindi_word():
    # "the" and "to" are romanized spellings of थे and तो in the word list, but here they are English.
    b = breakdown("go to the station", "go to a station")
    assert (b.wrong, b.wrong_en, b.words_en, b.words_indic) == (1, 1, 4, 0)


def test_word_language():
    assert word_language("2500") == "number"
    assert word_language("meeting") == "en"
    assert word_language("मीटिंग") == "en"  # Devanagari spelling of an English word in the word list
    assert word_language("कल") == "indic"
    assert word_language("മഴ") == "indic"


def test_buckets_always_sum_to_edits():
    cases = [
        ("", "something added"),
        ("something dropped", ""),
        ("हमारी बैठक 3:30 बजे शुरू होगी", "हमारी meeting 3:30 बजे start होगी"),
        ("price is 2,50,000 rupees", "price is 250000 rupees only"),
    ]
    for reference, hypothesis in cases:
        b = breakdown(reference, hypothesis)
        assert b.number + b.script + b.spacing + b.other_script + b.wrong == b.edits == count_errors(reference, hypothesis).word_edits
        assert b.wrong_en + b.wrong_indic + b.wrong_number == b.wrong


def test_score_sums_breakdowns_and_renders_them():
    clips = [
        Clip(id="a", audio="clips/a.wav", language="hi-en", reference="कल meeting है"),
        Clip(id="b", audio="clips/b.wav", language="hi-en", reference="order cancel करो"),
    ]
    transcripts = {
        "a": _transcript("a", "kal meeting hai"),
        "b": _transcript("b", "order cancel"),
    }
    report = score("run", clips, transcripts, {"a": "a", "b": "b"})
    assert report.breakdown_overall == breakdown("कल meeting है", "kal meeting hai") + breakdown(
        "order cancel करो", "order cancel"
    )
    assert report.breakdown_per_language["hi-en"].wrong_indic == 1
    assert "Indian-language words wrong" in render_breakdown(report, clips)
    assert Breakdown() + Breakdown() == Breakdown()


def _transcript(clip_id: str, text: str) -> Transcript:
    return Transcript(
        clip_id=clip_id, audio_sha256=clip_id, label="run", hypothesis=text, segments=[], unfinished_interim="", seconds=0
    )


def test_words_in_a_script_the_reference_never_uses_are_other_script():
    # Malayalam speech written in Cyrillic and in Tamil letters: the engine picked the wrong language.
    b, errors = explain("ഞാൻ നാളെ ഓഫീസിൽ വരില്ല", "нян нали офисил верилля")
    assert (b.other_script, b.wrong, b.edits) == (4, 0, 4)
    assert errors[0] == WordError("other script", "ഞാൻ", "нян")
    b = breakdown("ഇന്ന് നല്ല മഴ", "இந்த நல்ல மழை")
    assert (b.other_script, b.wrong) == (3, 0)


def test_hindi_in_urdu_script_and_romanized_malayalam_are_other_script():
    assert breakdown("क्या आप मुझे बता सकते हैं", "کیا آپ مجھے بتا سکتے ہیں").other_script == 6
    assert breakdown("ഞാൻ നാളെ വരില്ല", "njan nale varilla").other_script == 3


def test_scripts_the_reference_uses_and_digits_stay_ordinary_wrong_words():
    # hi-en uses both Devanagari and Latin, so a misheard word in either is an ordinary wrong word.
    b = breakdown("कल meeting है at 5 pm", "कल meating है at 6 pm")
    assert (b.other_script, b.wrong) == (0, 2)
    # Deletions have no hypothesis word, so they stay wrong.
    b = breakdown("ഞാൻ നാളെ വരില്ല", "нян")
    assert (b.other_script, b.wrong) == (1, 2)
    assert b.wrong_en + b.wrong_indic + b.wrong_number == b.wrong


def test_writing_system():
    from evaluation.breakdown import writing_system

    assert [writing_system(w) for w in ("कल", "meeting", "ഞാൻ", "нян", "کیا", "2500")] == [
        "DEVANAGARI", "LATIN", "MALAYALAM", "CYRILLIC", "ARABIC", None,
    ]
