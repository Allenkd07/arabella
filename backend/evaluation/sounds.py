"""Whether a Latin word and a Devanagari word sound the same: "click" / क्लिक, "tutorial" / ट्यूटोरियल.

The clean-up word list (hinglish.tsv) only knows the English words someone added to it, but every team's audio
has its own vocabulary: product names, technical words. This compares the consonant skeleton of both spellings
instead, so an English word written in Devanagari is recognised as the same word in another script without
being listed. It is only used across scripts (never to compare two Devanagari or two Latin words), and only in
scoring, since it cannot recover the English spelling from Devanagari.

The skeleton drops vowels, h, y and w (which are vowels or glides in one script and letters in the other),
merges letters that the two scripts spell differently (c/k, ch/च, g/j/z/ज, v/w, ph/f, th/t) and collapses
repeats. Words with a skeleton shorter than two consonants never match: too many short words share one.
"""

import re
import unicodedata

_DEVANAGARI_CONSONANTS = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "C", "छ": "C", "ज": "g", "झ": "g", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m",
    "र": "r", "ल": "l", "व": "v", "श": "s", "ष": "s", "स": "s",
    "ं": "n",  # anusvara: प्रिंट = print
}
_CHANDRABINDU = "\u0901"

# English spellings rewritten to the sound Devanagari would write, longest first.
_ENGLISH_RULES = [
    (re.compile(r"(?<=[aeiour])sion"), "gn"),  # version / वर्जन, television / टेलीविजन
    (re.compile(r"[ts]ion"), "sn"),  # station / स्टेशन, tension / टेंशन
    (re.compile(r"ture"), "Cr"),  # picture / पिक्चर
    (re.compile(r"^x"), "z"),  # xenon / जेनॉन
    (re.compile(r"x"), "ks"),  # context / कॉन्टेक्स्ट
    (re.compile(r"ph"), "f"),
    (re.compile(r"ck"), "k"),
    (re.compile(r"ch"), "C"),  # upper case: the c rules below leave it alone
    (re.compile(r"sh"), "s"),
    (re.compile(r"th"), "t"),
    (re.compile(r"gh"), ""),  # right / राइट
    (re.compile(r"c(?=[eiy])"), "s"),  # office / ऑफिस
    (re.compile(r"c"), "k"),
    (re.compile(r"q"), "k"),
    (re.compile(r"j"), "g"),  # g and j are one class: page / पेज, get / गेट
    (re.compile(r"z"), "g"),  # ज़ is written ज once nukta is folded: xenon / जेनॉन
    (re.compile(r"w(?![aeiou])"), ""),  # window / विंडो: a w that is part of a vowel
    (re.compile(r"w"), "v"),
]
_DROP = re.compile(r"[aeiouyh]")
_REPEATS = re.compile(r"(.)\1+")
_LATIN = re.compile(r"[a-z]+")


def _devanagari_skeleton(word: str) -> str:
    letters = unicodedata.normalize("NFD", word).replace(_CHANDRABINDU, "ं")
    # Vowels, matras, virama and nukta map to nothing; scoring folds nukta away anyway, so ज़ is ज.
    letters = re.sub("ं(?=[पफबभम])", "म", letters)  # anusvara before p/b/m sounds is m: थंबनेल = thumbnail
    return _REPEATS.sub(r"\1", "".join(_DEVANAGARI_CONSONANTS.get(ch, "") for ch in letters))


def _latin_skeleton(word: str) -> str:
    word = word.lower()
    for pattern, replacement in _ENGLISH_RULES:
        word = pattern.sub(replacement, word)
    return _REPEATS.sub(r"\1", _DROP.sub("", word))


def sounds_same(word_a: str | None, word_b: str | None) -> bool:
    """True when one word is Latin, the other Devanagari, and their consonant skeletons match."""
    if not word_a or not word_b:
        return False
    if _LATIN.fullmatch(word_b.lower()):
        word_a, word_b = word_b, word_a
    if not _LATIN.fullmatch(word_a.lower()) or not all("\u0900" <= ch <= "\u097f" for ch in word_b):
        return False
    latin = _latin_skeleton(word_a)
    return len(latin) >= 2 and latin == _devanagari_skeleton(word_b)
