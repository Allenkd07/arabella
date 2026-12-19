"""Why a transcript differs from its reference: format variants versus words the engine got wrong.

Every word edit that WER counts goes into exactly one bucket, so the buckets always add up to the WER numerator:

  number   a number written in another format (5:00 p.m. / 5 pm, 2,500 / 2500)
  script   a word written in the other script (ऑर्डर / order, kal / कल), as listed in the clean-up word list,
           or a Latin word and an unlisted Devanagari word that sound the same (click / क्लिक; see sounds.py)
  spelling two spellings of one word in the same Indian script that differ only in vowel length or nasal
           spelling (करुंगी / करूंगी, हिन्दी / हिंदी, കുറേ / കുറെ); words in the word list are exempt (की / कि
           are different words)
  spacing  the same letters split into words differently (മീൻകറിയും / മീൻ കറിയും), including Malayalam words
           joined by sandhi, where joining changes the letters at the join (കുട എടുക്കാൻ / കുടയെടുക്കാൻ,
           എനിക്ക് ഒരു / എനിക്കൊരു)
  other script  a wrong word written in a script the reference never uses: Malayalam speech written in
           Cyrillic or Tamil letters, Hindi in Urdu script, romanized Malayalam. Usually the engine picked
           the wrong language, or wrote the right sounds in the wrong alphabet
  wrong    everything else: the engine wrote a different word, dropped one or added one

The buckets are measured as a ladder: the edits that disappear when numbers are written one way on both sides,
then those that also disappear when both sides are put in one script, then spacing runs in what is left;
of the remaining pairs, those whose hypothesis word is in a script absent from the reference are other script.

Wrong words are also split by the language of the word (the reference word, or the added word for an
insertion), as it is written: English (Latin letters, or a Devanagari spelling of an English word in the word
list), Indian language (Indic script) or number. So a reference in romanized Hindi counts as English, and an
English word in Malayalam script as Indian language, since there is no Malayalam word list yet.
"""

import re
import unicodedata
from dataclasses import dataclass, fields

from app.postprocess.numbers import normalize_numbers
from app.postprocess.script import Lexicon, default_lexicon, devanagari_key
from evaluation.metrics import align, edit_distance, normalize
from evaluation.sounds import sounds_same, spelling_key

_LATIN_WORD = re.compile(r"[a-z]+")
WORD_LANGUAGES = ("en", "indic", "number")


@dataclass(frozen=True)
class Breakdown:
    """Counts summed across clips, like ErrorCounts."""

    words: int = 0  # reference words, as WER counts them
    edits: int = 0  # word edits, as WER counts them; = number + script + spelling + spacing + other_script + wrong
    number: int = 0
    script: int = 0
    spelling: int = 0
    spacing: int = 0
    other_script: int = 0
    wrong: int = 0
    wrong_en: int = 0  # wrong split by word language; the three add up to wrong
    wrong_indic: int = 0
    wrong_number: int = 0
    words_en: int = 0  # reference words by language, counted after numbers are put in one format
    words_indic: int = 0
    words_number: int = 0

    def __add__(self, other: "Breakdown") -> "Breakdown":
        return Breakdown(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


@dataclass(frozen=True)
class WordError:
    kind: str  # "spacing", "other script" or "wrong"
    reference: str  # reference words of this error, space-separated; "" for an insertion
    hypothesis: str  # hypothesis words; "" for a deletion


def word_language(word: str, lexicon: Lexicon | None = None) -> str:
    """Language of a normalized word as written: "number", "en" or "indic"."""
    if any(ch.isdigit() for ch in word):
        return "number"
    if _LATIN_WORD.fullmatch(word):
        return "en"
    if _is_devanagari(word) and devanagari_key(word) in (lexicon or default_lexicon()).devanagari_to_english:
        return "en"
    return "indic"


def writing_system(word: str) -> str | None:
    """Unicode script of a word's first letter ("LATIN", "DEVANAGARI", "MALAYALAM", "CYRILLIC", …); None for
    digits and symbols, which every script shares."""
    for ch in word:
        if ch.isalpha():
            return unicodedata.name(ch, "UNKNOWN").split()[0]
    return None


def explain(reference: str, hypothesis: str, lexicon: Lexicon | None = None) -> tuple[Breakdown, list[WordError]]:
    """The breakdown for one clip, and its spacing and wrong-word errors in reading order."""
    lexicon = lexicon or default_lexicon()
    raw_ref, raw_hyp = normalize(reference).split(), normalize(hypothesis).split()
    edits = edit_distance(raw_ref, raw_hyp)
    ref, hyp = _words(reference), _words(hypothesis)
    if edit_distance(ref, hyp) > edits:  # numbers read on one side only ("two thousands" / "two thousand")
        ref, hyp = raw_ref, raw_hyp
    ref_keys = [_script_key(w, lexicon) for w in ref]
    hyp_keys = [_script_key(w, lexicon) for w in hyp]

    after_numbers = edit_distance(ref, hyp)
    pairs = [
        _Pair(
            ref_keys[i] if i is not None else None,
            hyp_keys[j] if j is not None else None,
            ref[i] if i is not None else None,
            hyp[j] if j is not None else None,
        )
        for i, j in align(ref_keys, hyp_keys)
    ]
    listed = _listed_devanagari(lexicon)
    kinds = [_match(pair, listed) for pair in pairs]
    errors = _errors(pairs, [kind is not None for kind in kinds])
    spelling = kinds.count("spelling")
    after_script = sum(len(e.pairs) for e in errors)
    spacing = sum(len(e.pairs) for e in errors if e.kind == "spacing")
    reference_scripts = {writing_system(w) for w in ref} - {None}
    for error in errors:  # wrong errors hold one pair each
        hyp_script = writing_system(error.pairs[0].hyp_word or "")
        if error.kind == "wrong" and reference_scripts and hyp_script and hyp_script not in reference_scripts:
            error.kind = "other script"
    other_script = sum(len(e.pairs) for e in errors if e.kind == "other script")

    wrong = dict.fromkeys(WORD_LANGUAGES, 0)
    for error in errors:
        if error.kind == "wrong":
            for pair in error.pairs:
                wrong[word_language(pair.ref_word or pair.hyp_word, lexicon)] += 1
    totals = dict.fromkeys(WORD_LANGUAGES, 0)
    for word in ref:
        totals[word_language(word, lexicon)] += 1

    breakdown = Breakdown(
        words=len(raw_ref),
        edits=edits,
        number=edits - after_numbers,
        script=after_numbers - after_script - spelling,
        spelling=spelling,
        spacing=spacing,
        other_script=other_script,
        wrong=after_script - spacing - other_script,
        wrong_en=wrong["en"],
        wrong_indic=wrong["indic"],
        wrong_number=wrong["number"],
        words_en=totals["en"],
        words_indic=totals["indic"],
        words_number=totals["number"],
    )
    return breakdown, [e.public() for e in errors]


def breakdown(reference: str, hypothesis: str, lexicon: Lexicon | None = None) -> Breakdown:
    return explain(reference, hypothesis, lexicon)[0]


def _words(text: str) -> list[str]:
    """Words with numbers in one format; normalize() would otherwise split 5:00 p.m. into 5 00 p m."""
    return normalize(normalize_numbers(text)).split()


def _is_devanagari(word: str) -> bool:
    return "ऀ" <= word[0] <= "ॿ"


def _script_key(word: str, lexicon: Lexicon) -> str:
    """One spelling per word whichever script it is written in: Hindi words in Devanagari, English in Latin.
    Only for comparing: "the" and थे get the same key, but the word's language is taken from how it is written."""
    if _LATIN_WORD.fullmatch(word):
        word = lexicon.roman_to_hindi.get(word, word)
    if _is_devanagari(word):
        key = devanagari_key(word)
        return lexicon.devanagari_to_english.get(key, key).lower()
    return word


@dataclass(frozen=True)
class _Pair:
    ref_key: str | None  # None on an insertion
    hyp_key: str | None  # None on a deletion
    ref_word: str | None  # the words as written, for display and word language
    hyp_word: str | None


@dataclass
class _Error:
    kind: str
    pairs: list[_Pair]

    def public(self) -> WordError:
        return WordError(
            self.kind,
            " ".join(p.ref_word for p in self.pairs if p.ref_word is not None),
            " ".join(p.hyp_word for p in self.pairs if p.hyp_word is not None),
        )


def _listed_devanagari(lexicon: Lexicon) -> set[str]:
    """Devanagari words the word list knows: for these the list, not their sound, decides (टीम is team, not
    time; कल is Hindi, not call)."""
    return {devanagari_key(w) for w in lexicon.roman_to_hindi.values()} | set(lexicon.devanagari_to_english)


def _match(pair: _Pair, listed: set[str]) -> str | None:
    """How a reference and hypothesis word are the same word: "same" (equal keys: identical, a number format or
    listed script variant), "spelling", "script" (by sound), or None when they are different words."""
    if pair.ref_key == pair.hyp_key:
        return "same"
    words = (pair.ref_word, pair.hyp_word)
    if not all(words) or any(_is_devanagari(w) and devanagari_key(w) in listed for w in words):
        return None
    same_script = writing_system(words[0]) == writing_system(words[1]) != "LATIN"
    if same_script and spelling_key(words[0]) == spelling_key(words[1]):
        return "spelling"
    return "script" if sounds_same(*words) else None


def _errors(pairs: list[_Pair], matched: list[bool]) -> list[_Error]:
    """Groups the non-matching pairs: within each run between matches, the shortest stretches whose reference
    and hypothesis letters are the same are spacing errors; every other pair is a wrong-word error."""
    errors: list[_Error] = []
    run: list[_Pair] = []
    for pair, is_match in zip(pairs, matched):
        if is_match:
            errors.extend(_split_run(run))
            run = []
        else:
            run.append(pair)
    errors.extend(_split_run(run))
    return errors


def _split_run(run: list[_Pair]) -> list[_Error]:
    errors: list[_Error] = []
    start = 0
    while start < len(run):
        end = _spacing_end(run, start)
        if end is None:
            errors.append(_Error("wrong", [run[start]]))
            start += 1
        else:
            errors.append(_Error("spacing", run[start:end]))
            start = end
    return errors


def _spacing_end(run: list[_Pair], start: int) -> int | None:
    """End of the shortest stretch from start (two pairs or more) that only joins or splits words."""
    for end in range(start + 2, len(run) + 1):
        ref = "".join(p.ref_key for p in run[start:end] if p.ref_key is not None)
        hyp = "".join(p.hyp_key for p in run[start:end] if p.hyp_key is not None)
        if ref and _join_key(ref) == _join_key(hyp):
            return end
    return None


# Malayalam sandhi: joining two words turns a word-initial vowel into a vowel sign, drops the virama or chillu
# before it (എനിക്ക് ഒരു -> എനിക്കൊരു, അവൻ ഇവിടെ -> അവനിവിടെ) or inserts a glide (കുട എടുക്കാൻ -> കുടയെടുക്കാൻ).
_ML_VOWEL_SIGNS = str.maketrans({
    "അ": "", "ആ": "ാ", "ഇ": "ി", "ഈ": "ീ", "ഉ": "ു", "ഊ": "ൂ", "ഋ": "ൃ",
    "എ": "െ", "ഏ": "േ", "ഐ": "ൈ", "ഒ": "ൊ", "ഓ": "ോ", "ഔ": "ൌ",
})
_ML_CHILLU = str.maketrans({"ൺ": "ണ", "ൻ": "ന", "ർ": "ര", "ൽ": "ല", "ൾ": "ള", "ൿ": "ക", "\u0d4d": "", "\u200d": ""})
_ML_GLIDE = re.compile(r"[യവ](?=[\u0d3e-\u0d4c\u0d57])")


def _join_key(letters: str) -> str:
    """The letters of a stretch with the changes sandhi makes at Malayalam word joins undone, so a joined
    and a split spelling compare equal. Text in other scripts is unchanged."""
    if not any("\u0d00" <= ch <= "\u0d7f" for ch in letters):
        return letters
    letters = unicodedata.normalize("NFC", letters).translate(_ML_VOWEL_SIGNS).translate(_ML_CHILLU)
    return unicodedata.normalize("NFC", _ML_GLIDE.sub("", letters))
