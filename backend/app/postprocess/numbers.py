"""One format for numbers, whichever way the engine wrote them.

Gemini turns spoken numbers into digits itself ("साढ़े तीन बजे" -> "3:30 बजे", "two thousand five hundred"
-> "2500"), but formats them inconsistently. Other engines spell English numbers out ("seven thirty") or
write am/pm in Devanagari ("5 पी एम"). This makes the format uniform:

  5:00 p.m. / 5 PM / 5pm / 5 पी एम  -> 5 pm        7:30 A.M. -> 7:30 am      5:00 बजे -> 5 बजे
  2,500 / 2,50,000                  -> 2500 / 250000
  two thousand five hundred         -> 2500        seven thirty -> 7:30      five pm -> 5 pm

  तीन हजार चार सौ बारह              -> 3412        साढ़े तीन बजे -> 3:30 बजे   पांच रुपये -> 5 रुपये

Number words (English, and Hindi in Devanagari) become digits only where they are clearly a number: a run of two
or more number words, one word from ten up, or zero to nine right before a unit ("five pm", "तीन बजे"). So
"the one I like", "two of us", "एक लड़का" (a boy) and "पानी दो" (give water) stay words. Hindi fractions of an
hour (साढ़े, सवा, पौने, डेढ़, ढाई) are read only before बजे.

दो is both "two" and "give". After a number it is read as "give" only when it ends a sentence that names who
receives ("मुझे दो हजार दो" -> "मुझे 2000 दो"); otherwise it is part of the number ("दो हजार दो में" -> "2002 में").
"""

import re
import unicodedata

# A clock time with am/pm. The final dot of "p.m." is kept when it also ends the sentence.
_AM_PM = re.compile(
    r"(?<![\d:.])(\d{1,2})(?::(\d{2}))?\s?([ap])\.?\s?m\b(?:\.(?!\s+(?-i:[A-Z])|\s*$))?",
    re.IGNORECASE,
)
# am/pm written in Devanagari after a time ("5 पी एम", "7:30 ए.एम."); only after digits, since पी alone is a
# Hindi word ("drank").
_DEVANAGARI_AM_PM = re.compile(r"(?<![\d:.])(\d{1,2}(?::\d{2})?)\s?(पी|ए)\.?\s?एम\.?(?![ऀ-ॿ])")
_ON_THE_HOUR_BAJE = re.compile(r"(?<![\d:.])(\d{1,2}):00(?=\s*बजे)")
# Western (2,500,000) or Indian (2,50,000) digit grouping; lists such as "1,2,3" do not match.
# A comma not followed by a digit is punctuation, so "6,41,321, 8,03,412" holds two numbers.
_GROUPED = re.compile(r"(?<!\d)(?<!\d,)(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?!\d|,\d|\.\d)")

_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_TEENS = {w: i + 10 for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)}
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "million": 1_000_000, "crore": 10_000_000,
           "crores": 10_000_000}
# Hindi 1-99 (each its own word), with common spelling variants.
_HINDI_SMALL = """
एक 1|दो 2|तीन 3|चार 4|पांच,पाँच 5|छह,छः,छै,छे 6|सात 7|आठ 8|नौ 9|दस 10|ग्यारह 11|बारह 12|तेरह 13|चौदह 14
पंद्रह,पन्द्रह 15|सोलह 16|सत्रह 17|अठारह 18|उन्नीस 19|बीस 20|इक्कीस 21|बाईस 22|तेईस 23|चौबीस 24|पच्चीस 25
छब्बीस 26|सत्ताईस 27|अट्ठाईस,अठाईस 28|उनतीस 29|तीस 30|इकतीस,इकत्तीस,एकतीस 31|बत्तीस 32|तैंतीस 33|चौंतीस 34
पैंतीस 35|छत्तीस 36|सैंतीस 37|अड़तीस 38|उनतालीस,उनचालीस 39|चालीस 40|इकतालीस,एकतालीस 41|बयालीस 42|तैंतालीस 43
चवालीस,चौवालीस 44|पैंतालीस 45|छियालीस 46|सैंतालीस 47|अड़तालीस 48|उनचास 49|पचास 50|इक्यावन,एक्यावन 51|बावन 52
तिरपन 53|चौवन,चौंवन 54|पचपन 55|छप्पन 56|सत्तावन 57|अट्ठावन 58|उनसठ 59|साठ 60|इकसठ,एकसठ 61|बासठ 62|तिरसठ 63
चौंसठ 64|पैंसठ 65|छियासठ 66|सड़सठ,सरसठ 67|अड़सठ 68|उनहत्तर 69|सत्तर 70|इकहत्तर,एकहत्तर 71|बहत्तर 72|तिहत्तर 73
चौहत्तर 74|पचहत्तर 75|छिहत्तर 76|सतहत्तर 77|अठहत्तर 78|उन्यासी,उन्नासी 79|अस्सी 80|इक्यासी,एक्यासी 81|बयासी 82
तिरासी 83|चौरासी 84|पचासी 85|छियासी 86|सत्तासी 87|अट्ठासी 88|नवासी 89|नब्बे 90|इक्यानवे,एक्यानवे 91|बानवे 92
तिरानवे 93|चौरानवे 94|पचानवे 95|छियानवे 96|सत्तानवे 97|अट्ठानवे 98|निन्यानवे,निन्यानबे 99
"""
_HINDI_SCALES = {"हजार": 1_000, "हज़ार": 1_000, "लाख": 100_000, "करोड़": 10_000_000, "करोड": 10_000_000}
# Fractions of an hour, read only before बजे: (added to the next number, or a fixed time).
_HINDI_HOUR_PARTS = {"साढे": 30, "सवा": 15, "पौने": -15}  # keys without nukta, as _key() gives them
_HINDI_FIXED_TIMES = {"डेढ": "1:30", "ढाई": "2:30"}


def _key(word: str) -> str:
    """Lookup key: lower case, and Devanagari without nukta and chandrabindu (engines use them inconsistently)."""
    decomposed = unicodedata.normalize("NFD", word.lower()).replace("\u093c", "").replace("\u0901", "\u0902")
    return unicodedata.normalize("NFC", decomposed)


# word key -> (kind, value). Kinds follow English grammar: a Hindi 1-99 word behaves like an English teen (it
# can start a number or follow hundred/a scale, and be followed by hundred or a scale).
_KINDS: dict[str, tuple[str, int]] = {}
_KINDS.update({w: ("ones", v) for w, v in _ONES.items()})
_KINDS.update({w: ("teen", v) for w, v in _TEENS.items()})
_KINDS.update({w: ("tens", v) for w, v in _TENS.items()})
_KINDS.update({w: ("scale", v) for w, v in _SCALES.items()})
_KINDS["hundred"] = ("hundred", 100)
for _entry in re.split(r"[|\n]", _HINDI_SMALL):
    if _entry.strip():
        _spellings, _value = _entry.split()
        _KINDS.update({_key(w): ("teen", int(_value)) for w in _spellings.split(",")})
_KINDS.update({_key(w): ("scale", v) for w, v in _HINDI_SCALES.items()})
_KINDS[_key("सौ")] = ("hundred", 100)
_NUMBER_WORDS = set(_KINDS)
# Words after which a lone zero to nine is a quantity or a time.
_UNITS = {
    "o'clock", "rupee", "rupees", "rs", "percent", "minute", "minutes", "hour",
    "hours", "day", "days", "week", "weeks", "month", "months", "year", "years", "km", "kg", "baje", "बजे",
    "रुपये", "रुपए", "रुपया", "रूपये", "प्रतिशत", "परसेंट", "मिनट", "घंटे", "घंटा", "दिन", "साल", "महीने",
    "महीना", "हफ्ते", "किलो", "किलोमीटर",
}
_TIME_UNITS = {"o'clock", "baje", "बजे"}
# Matched after NFC with the nukta optional: engines write साढ़े, साढे or ढ + a separate nukta.
_HOUR_PART = re.compile(
    r"(?<![ऀ-ॿ])(?P<part>सा\u0922\u093c?े|सवा|पौने|डे\u0922\u093c?|ढाई)(?:\s+(?P<hour>\d{1,2}))?(?=\s*बजे)"
)
_UNIT_AFTER = re.compile(
    r"\s*(?:(?P<time>[ap]\.?\s?m\b)|(?P<unit>" + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True))
    + r")(?![\w'ऀ-ॿ]))",
    re.IGNORECASE,
)
_GIVE = "दो"
_RECIPIENTS = {"मुझे", "मुझको", "हमें", "हमको", "उसे", "उसको", "उन्हें", "उनको", "इसे", "इसको", "इन्हें", "इनको", "को"}
# Right before a number these make it a name or a year, which may end in two: कमरा नंबर तीन सौ दो, सन दो हजार दो.
_NUMBER_LABELS = {"नंबर", "नम्बर", "number", "कमरा", "रूम", "room", "धारा", "सन", "सन्", "साल", "वर्ष"}
_SENTENCE_END = re.compile(r"\s*(?:(?:ना|न|जी|प्लीज़?|please)\s*)?(?:[।.!?,]|$)", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[ऀ-ॣ०-ॿ]+")
_JOIN = re.compile(r"[ \t]*-?[ \t]*")  # what may separate words of one number: spaces or a hyphen


_RECIPIENT_KEYS = {_key(w) for w in _RECIPIENTS}
_LABEL_KEYS = {_key(w) for w in _NUMBER_LABELS}


class _Number:
    """One number being read word by word; add() refuses a word that cannot continue it."""

    def __init__(self) -> None:
        self.total = 0  # finished thousands/lakhs/crores
        self.current = 0  # the part below the last scale word
        self.last: str | None = None  # kind of the last word
        self.scale = 10**12  # the smallest scale used so far; later scales must be smaller
        self.words: list[str] = []

    def add(self, word: str) -> bool:
        kind, value = _KINDS[word]
        if kind in ("ones", "teen"):
            ok = self.last in (None, "hundred", "scale") or (self.last == "tens" and kind == "ones" and value != 0)
            if ok:
                self.current += value
                self.last = kind
        elif kind == "tens":
            ok = self.last in (None, "hundred", "scale")
            if ok:
                self.current += value
                self.last = "tens"
        elif kind == "hundred":
            ok = self.last in ("ones", "teen", "tens") and 0 < self.current < 100
            if ok:
                self.current *= 100
                self.last = "hundred"
        else:
            scale = value
            ok = self.last in ("ones", "teen", "tens", "hundred") and scale < self.scale and self.current > 0
            if ok:
                self.total += self.current * scale
                self.current, self.scale, self.last = 0, scale, "scale"
        if ok:
            self.words.append(word)
        return ok

    def drop_two(self) -> None:
        """Takes back a final दो that turned out to be the verb."""
        self.words.pop()
        self.current -= 2

    @property
    def value(self) -> int:
        return self.total + self.current


def _render(numbers: list[_Number], unit: str | None, hyphenated: bool = False) -> list[str] | None:
    """Digits for each number of a run, or None to keep the words. unit: the word right after the run, if it
    is one of _UNITS or am/pm. "seven thirty" is a time, 7:30, unless a non-time unit follows ("two twenty
    rupees") or a hyphen joins them ("ten-twelve", a range)."""
    if (
        not hyphenated
        and (unit is None or unit in _TIME_UNITS or unit == "am/pm")
        and len(numbers) == 2
        and len(numbers[0].words) == 1
        and 1 <= numbers[0].value <= 12
        and (numbers[1].words[0] in _TENS or numbers[1].words[0] in _TEENS)
        and 10 <= numbers[1].value <= 59
    ):
        return [f"{numbers[0].value}:{numbers[1].value:02d}"]
    if len(numbers) == 1 and len(numbers[0].words) == 1 and numbers[0].value < 10 and unit is None:
        return None
    if len(numbers) == 2 and all(len(n.words) == 1 and n.value < 10 for n in numbers):
        return None  # "दो चार दिन", "एक दो बार": a few, not two numbers
    return [str(n.value) for n in numbers]


def _ends_in_give(text: str, words: list[re.Match[str]], start: int, end: int) -> bool:
    """Whether the last word of the number run words[start:end] is the verb दो, "give" (see the module docstring)."""
    if end - start < 2 or words[end - 1].group() != _GIVE or not _SENTENCE_END.match(text, words[end - 1].end()):
        return False
    sentence_start = max(text.rfind(mark, 0, words[start].start()) for mark in "।.!?") + 1
    before = [_key(w.group()) for w in words[:start] if w.start() >= sentence_start]
    return bool(_RECIPIENT_KEYS.intersection(before)) and before[-1] not in _LABEL_KEYS


def number_words_to_digits(text: str) -> str:
    words = list(_WORD.finditer(text))
    out: list[str] = []
    position = 0
    i = 0
    while i < len(words):
        if _key(words[i].group()) not in _NUMBER_WORDS:
            i += 1
            continue
        # The run of number words starting here, joined only by spaces or hyphens ("and" inside a number).
        start, end = i, i
        numbers = [_Number()]
        boundaries = [start]  # index of the first word of each number
        while end < len(words):
            word = _key(words[end].group())
            if end > start and not _JOIN.fullmatch(text[words[end - 1].end() : words[end].start()]):
                break
            if word == "and" and numbers[-1].last in ("hundred", "scale") and end + 1 < len(words):
                following = _key(words[end + 1].group())
                if _KINDS.get(following, ("",))[0] in ("ones", "teen", "tens"):
                    end += 1
                    continue
            if word not in _NUMBER_WORDS:
                break
            if not numbers[-1].add(word):
                numbers.append(_Number())
                boundaries.append(end)
                if not numbers[-1].add(word):  # "hundred" or a scale word cannot start a number
                    numbers.pop()
                    boundaries.pop()
                    break
            end += 1
        if end > start and _key(words[end - 1].group()) == "and":
            end -= 1
        if end == start:  # "hundred" or a scale word on its own
            i += 1
            continue
        if _ends_in_give(text, words, start, end):
            end -= 1
            numbers[-1].drop_two()
            if not numbers[-1].words:
                numbers.pop()
                boundaries.pop()
        after = _UNIT_AFTER.match(text, words[end - 1].end())
        unit = None if after is None else "am/pm" if after.group("time") else after.group("unit").lower()
        hyphenated = any("-" in text[words[b - 1].end() : words[b].start()] for b in boundaries[1:])
        rendered = _render(numbers, unit, hyphenated) if numbers[0].words else None
        if rendered is None:
            i = max(end, i + 1)
            continue
        out.append(text[position : words[start].start()])
        if len(rendered) == 1:
            out.append(rendered[0])
        else:  # separate numbers keep what was between them ("five-six" -> "5-6")
            for k, digits in enumerate(rendered):
                if k:
                    out.append(text[words[boundaries[k] - 1].end() : words[boundaries[k]].start()])
                out.append(digits)
        position = words[end - 1].end()
        i = end
    out.append(text[position:])
    return "".join(out)


def _am_pm(match: re.Match[str]) -> str:
    hour, minutes, half = match.group(1), match.group(2), match.group(3).lower()
    if not 1 <= int(hour) <= 12 or (minutes is not None and int(minutes) > 59):
        return match.group()
    clock = str(int(hour)) if minutes in (None, "00") else f"{int(hour)}:{minutes}"
    return f"{clock} {half}m"


def _hour_part(match: re.Match[str]) -> str:
    part, hour = _key(match.group("part")), match.group("hour")
    if part in _HINDI_FIXED_TIMES:
        return match.group() if hour else _HINDI_FIXED_TIMES[part]
    if hour is None or not 1 <= int(hour) <= 12:
        return match.group()
    minutes = int(hour) * 60 + _HINDI_HOUR_PARTS[part]
    return f"{(minutes // 60 - 1) % 12 + 1}:{minutes % 60:02d}"


def normalize_numbers(text: str) -> str:
    text = number_words_to_digits(text)
    text = _HOUR_PART.sub(_hour_part, unicodedata.normalize("NFC", text))
    text = _DEVANAGARI_AM_PM.sub(lambda m: f"{m.group(1)} {'p' if m.group(2) == 'पी' else 'a'}m", text)
    text = _AM_PM.sub(_am_pm, text)
    text = _ON_THE_HOUR_BAJE.sub(lambda m: str(int(m.group(1))), text)
    return _GROUPED.sub(lambda m: m.group().replace(",", ""), text)
