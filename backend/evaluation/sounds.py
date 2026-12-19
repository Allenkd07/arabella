"""Whether a Latin word and a Devanagari word sound the same: "click" / क्लिक, "tutorial" / ट्यूटोरियल.

The clean-up word list (hinglish.tsv) only knows the English words someone added to it, but every team's audio
has its own vocabulary: product names, technical words. This compares the consonant skeleton of both spellings
instead, so an English word written in Devanagari is recognised as the same word in another script without
being listed. It is only used across scripts (never to compare two Devanagari or two Latin words), and only in
scoring, since it cannot recover the English spelling from Devanagari.

The skeleton drops vowels, h, y and w (which are vowels or glides in one script and letters in the other),
merges letters that the two scripts spell differently (c/k, ch/च, g/j/z/ज, v/w, ph/f, th/t) and collapses
repeats. A word with no consonant at all never matches by skeleton; single letters are matched by their names
instead (x / एक्स, y / वाई). The scorer only asks about Devanagari words that are not in the word list, so short
Hindi words such as पे or और are never taken for English ones.

spelling_key() is for the other direction: two spellings of one word in the same Indian script that differ only
in vowel length (करुंगी / करूंगी, കുറേ / കുറെ) or, in Devanagari, in how a nasal is written (हिन्दी / हिंदी),
which writers use interchangeably.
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
_LETTER_NAMES = {
    "a": ("ए", "अ"), "b": ("बी",), "c": ("सी",), "d": ("डी",), "e": ("ई",), "f": ("एफ",), "g": ("जी",),
    "h": ("एच",), "i": ("आई",), "j": ("जे",), "k": ("के",), "l": ("एल",), "m": ("एम",), "n": ("एन",), "o": ("ओ",),
    "p": ("पी",), "q": ("क्यू",), "r": ("आर",), "s": ("एस",), "t": ("टी",), "u": ("यू",), "v": ("वी",),
    "w": ("डब्ल्यू", "डबल्यू"), "x": ("एक्स",), "y": ("वाई",), "z": ("जेड", "ज़ेड"),
}
# Long vowels written short, and a nasal consonant with virama before another consonant written as anusvara.
_LONG_VOWELS = str.maketrans({
    "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ",  # Devanagari
    "ീ": "ി", "ൂ": "ു", "േ": "െ", "ോ": "ൊ", "ഈ": "ഇ", "ഊ": "ഉ", "ഏ": "എ", "ഓ": "ഒ",  # Malayalam
})
_NASAL_CLUSTER = re.compile("[ङञणनम]्(?=[क-ह])")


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
    if len(word_a) == 1:
        nfc = unicodedata.normalize("NFC", word_b)
        return any(unicodedata.normalize("NFC", name) == nfc for name in _LETTER_NAMES.get(word_a.lower(), ()))
    latin = _latin_skeleton(word_a)
    return len(latin) >= 1 and latin == _devanagari_skeleton(word_b)


def spelling_key(word: str) -> str:
    """One spelling for Devanagari or Malayalam words that differ only in vowel length (or Devanagari nasal
    spelling); other words unchanged."""
    if not any("\u0900" <= ch <= "\u097f" or "\u0d00" <= ch <= "\u0d7f" for ch in word):
        return word
    word = unicodedata.normalize("NFC", word).translate(_LONG_VOWELS)
    return _NASAL_CLUSTER.sub("ं", word)
