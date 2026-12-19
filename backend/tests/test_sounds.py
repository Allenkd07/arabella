import pytest

from evaluation.breakdown import breakdown
from evaluation.sounds import sounds_same


@pytest.mark.parametrize(
    ("latin", "devanagari"),
    [
        ("click", "क्लिक"), ("menu", "मेन्यू"), ("tutorial", "ट्यूटोरियल"), ("print", "प्रिंट"), ("xenon", "जेनॉन"),
        ("page", "पेज"), ("office", "ऑफिस"), ("context", "कॉन्टेक्स्ट"), ("window", "विंडो"), ("right", "राइट"),
        ("options", "ऑप्शन्स"), ("version", "वर्जन"), ("thumbnail", "थंबनेल"), ("input", "इनपुट"), ("pm", "पियम"),
        ("change", "चेंज"), ("picture", "पिक्चर"), ("chat", "चैट"), ("cancel", "कैंसिल"),
    ],
)
def test_english_words_match_their_devanagari_spelling(latin, devanagari):
    assert sounds_same(latin, devanagari) and sounds_same(devanagari, latin)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("click", "किया"),  # different consonants
        ("is", "इस"),  # skeleton too short to trust
        ("click", "clik"),  # both Latin: never compared by sound
        ("क्लिक", "क्लिक्स"),  # both Devanagari
        ("click", None),
    ],
)
def test_other_pairs_do_not_match(a, b):
    assert not sounds_same(a, b)


def test_unlisted_english_words_in_devanagari_are_script_not_wrong():
    b = breakdown("tools menu पर click करें", "टूल्स मेन्यू पर क्लिक करें")
    assert (b.script, b.wrong) == (3, 0)


def test_the_word_list_overrides_sound_for_listed_devanagari_words():
    # टीम is listed as "team" and कल as Hindi, so they stay wrong although they share consonants with these.
    b = breakdown("time पे call करो", "टीम पे कल करो")
    assert (b.script, b.wrong) == (0, 2)
