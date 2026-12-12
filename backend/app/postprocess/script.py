"""Mixed-script output for Hindi-English speech: Hindi words in Devanagari, English words in Latin letters.

Gemini writes code-switched speech in either script, sentence by sentence ("मैंने ऑर्डर कैंसिल कर दिया" or
"kal meeting hai"). This rewrites both into one convention ("मैंने order cancel कर दिया", "कल meeting है")
using the word list in hinglish.tsv. It is deterministic and word-level: words not in the list are left as
they are, so an unknown word is never guessed wrong, only left unconverted.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

LEXICON = Path(__file__).with_name("hinglish.tsv")

# A Devanagari run (letters, matras, virama, nukta, Devanagari digits, joiners) excluding the dandas
# (U+0964, U+0965), or a Latin word with an optional apostrophe part ("don't").
_TOKEN = re.compile(r"[ऀ-ॣ०-ॿ‌‍]+|[A-Za-z]+(?:'[A-Za-z]+)?")
_NUKTA, _CHANDRABINDU, _ANUSVARA = "़", "ँ", "ं"

# A romanized sentence is treated as Hindi when it has at least this many unambiguous Hindi words, or one
# and they make up this share of its Latin words.
MIN_HINDI_WORDS = 2
MIN_HINDI_SHARE = 0.3


def devanagari_key(word: str) -> str:
    """Matching key that ignores nukta and chandrabindu, which speech engines use inconsistently."""
    decomposed = unicodedata.normalize("NFD", word).replace(_NUKTA, "").replace(_CHANDRABINDU, _ANUSVARA)
    return unicodedata.normalize("NFC", decomposed)


@dataclass
class Lexicon:
    roman_to_hindi: dict[str, str] = field(default_factory=dict)  # lowercase romanized spelling -> Devanagari
    ambiguous: set[str] = field(default_factory=set)  # romanized spellings that are also English words
    devanagari_to_english: dict[str, str] = field(default_factory=dict)  # devanagari_key -> English word


def parse_lexicon(text: str) -> Lexicon:
    lexicon = Lexicon()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or parts[0] not in ("hi", "en"):
            raise ValueError(f"{LEXICON.name} line {line_no}: expected 'hi|en<TAB>word<TAB>spellings'")
        origin, word, spellings = parts
        for spelling in (s.strip() for s in spellings.split(",") if s.strip()):
            if origin == "hi":
                ambiguous = spelling.endswith("*")
                key = spelling.rstrip("*").lower()
                _add(lexicon.roman_to_hindi, key, unicodedata.normalize("NFC", word), line_no)
                if ambiguous:
                    lexicon.ambiguous.add(key)
            else:
                _add(lexicon.devanagari_to_english, devanagari_key(spelling), word, line_no)
    return lexicon


def _add(mapping: dict[str, str], key: str, value: str, line_no: int) -> None:
    if mapping.get(key, value) != value:
        raise ValueError(f"{LEXICON.name} line {line_no}: {key!r} already maps to {mapping[key]!r}")
    mapping[key] = value


@lru_cache
def default_lexicon() -> Lexicon:
    return parse_lexicon(LEXICON.read_text(encoding="utf-8"))


def _is_devanagari(token: str) -> bool:
    return "ऀ" <= token[0] <= "ॿ"


def _is_romanized_hindi(latin_words: list[str], lexicon: Lexicon) -> bool:
    if not latin_words:
        return False
    hindi = sum(1 for w in latin_words if w in lexicon.roman_to_hindi and w not in lexicon.ambiguous)
    return hindi >= MIN_HINDI_WORDS or (hindi >= 1 and hindi / len(latin_words) >= MIN_HINDI_SHARE)


def to_mixed_script(text: str, lexicon: Lexicon | None = None) -> str:
    """Rewrites one transcript segment; punctuation, spacing and unlisted words are kept as they are."""
    lexicon = lexicon or default_lexicon()
    latin_words = [m.group().lower() for m in _TOKEN.finditer(text) if not _is_devanagari(m.group())]
    convert_latin = _is_romanized_hindi(latin_words, lexicon)

    def replace(match: re.Match[str]) -> str:
        token = match.group()
        if _is_devanagari(token):
            return lexicon.devanagari_to_english.get(devanagari_key(token), token)
        if convert_latin:
            return lexicon.roman_to_hindi.get(token.lower(), token)
        return token

    return _TOKEN.sub(replace, text)
