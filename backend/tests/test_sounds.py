import pytest

from evaluation.breakdown import breakdown
from evaluation.sounds import sounds_same, spelling_key


@pytest.mark.parametrize(
    ("latin", "devanagari"),
    [
        ("click", "क्लिक"), ("menu", "मेन्यू"), ("tutorial", "ट्यूटोरियल"), ("print", "प्रिंट"), ("xenon", "जेनॉन"),
        ("page", "पेज"), ("office", "ऑफिस"), ("context", "कॉन्टेक्स्ट"), ("window", "विंडो"), ("right", "राइट"),
        ("options", "ऑप्शन्स"), ("version", "वर्जन"), ("thumbnail", "थंबनेल"), ("input", "इनपुट"), ("pm", "पियम"),
        ("x", "एक्स"), ("y", "वाई"), ("a", "अ"), ("to", "टू"), ("it", "इट"), ("of", "ऑफ"),
        ("change", "चेंज"), ("picture", "पिक्चर"), ("chat", "चैट"), ("cancel", "कैंसिल"),
    ],
)
def test_english_words_match_their_devanagari_spelling(latin, devanagari):
    assert sounds_same(latin, devanagari) and sounds_same(devanagari, latin)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("click", "किया"),  # different consonants
        ("a", "बी"),  # a letter name that is not the letter's
        ("a", "आ"),  # no consonant to compare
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


def test_spelling_key_folds_vowel_length_and_nasal_spelling_only():
    assert spelling_key("करुंगी") == spelling_key("करूंगी")
    assert spelling_key("हिन्दी") == spelling_key("हिंदी")
    assert spelling_key("का") != spelling_key("की")
    assert spelling_key("കുറേ") == spelling_key("കുറെ")
    assert spelling_key("click") == "click"


def test_spelling_variants_are_their_own_bucket_but_listed_words_stay_wrong():
    b = breakdown("मैं copy करुंगी", "मैं कॉपी करूंगी")
    assert (b.script, b.spelling, b.wrong) == (1, 1, 0)
    # की is a listed word ("of"); कि ("that") is a different word, not a spelling of it.
    b = breakdown("राम की किताब", "राम कि किताब")
    assert (b.spelling, b.wrong) == (0, 1)


def test_short_listed_hindi_words_are_not_taken_for_english():
    b = breakdown("मुझे pay it करना", "मुझे पे इट करना")
    assert (b.script, b.wrong) == (1, 1)  # इट = it; पे is the listed Hindi word, so "pay" -> पे stays wrong
