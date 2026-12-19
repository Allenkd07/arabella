"""One format for numbers, whichever way the engine wrote them.

Gemini turns spoken numbers into digits itself ("साढ़े तीन बजे" -> "3:30 बजे", "two thousand five hundred"
-> "2500"), but formats them inconsistently. Other engines spell English numbers out ("seven thirty") or
write am/pm in Devanagari ("5 पी एम"). This makes the format uniform:

  5:00 p.m. / 5 PM / 5pm / 5 पी एम  -> 5 pm        7:30 A.M. -> 7:30 am      5:00 बजे -> 5 बजे
  2,500 / 2,50,000                  -> 2500 / 250000
  two thousand five hundred         -> 2500        seven thirty -> 7:30      five pm -> 5 pm

English number words become digits only where they are clearly a number: a run of two or more number words,
one word from ten up, or zero to nine right before a unit ("five pm", "three rupees"). So "the one I like"
and "two of us" stay words. Hindi number words are left alone.
"""

import re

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
_GROUPED = re.compile(r"(?<![\d,])(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?![\d,]|\.\d)")

_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_TEENS = {w: i + 10 for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)}
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "million": 1_000_000, "crore": 10_000_000,
           "crores": 10_000_000}
_NUMBER_WORDS = _ONES.keys() | _TEENS.keys() | _TENS.keys() | _SCALES.keys() | {"hundred"}
# Words after which a lone zero to nine is a quantity or a time.
_UNITS = {
    "o'clock", "rupee", "rupees", "rs", "percent", "minute", "minutes", "hour",
    "hours", "day", "days", "week", "weeks", "month", "months", "year", "years", "km", "kg", "baje", "बजे",
}
_TIME_UNITS = {"o'clock", "baje", "बजे"}
_UNIT_AFTER = re.compile(
    r"\s*(?:(?P<time>[ap]\.?\s?m\b)|(?P<unit>" + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True))
    + r")(?![\w'ऀ-ॿ]))",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[ऀ-ॣ०-ॿ]+")
_JOIN = re.compile(r"[ \t]*-?[ \t]*")  # what may separate words of one number: spaces or a hyphen


class _Number:
    """One number being read word by word; add() refuses a word that cannot continue it."""

    def __init__(self) -> None:
        self.total = 0  # finished thousands/lakhs/crores
        self.current = 0  # the part below the last scale word
        self.last: str | None = None  # kind of the last word
        self.scale = 10**12  # the smallest scale used so far; later scales must be smaller
        self.words: list[str] = []

    def add(self, word: str) -> bool:
        if word in _ONES or word in _TEENS:
            ok = self.last in (None, "hundred", "scale") or (self.last == "tens" and word in _ONES and word != "zero")
            if ok:
                self.current += _ONES.get(word, _TEENS.get(word, 0))
                self.last = "ones" if word in _ONES else "teen"
        elif word in _TENS:
            ok = self.last in (None, "hundred", "scale")
            if ok:
                self.current += _TENS[word]
                self.last = "tens"
        elif word == "hundred":
            ok = self.last in ("ones", "teen", "tens") and 0 < self.current < 100
            if ok:
                self.current *= 100
                self.last = "hundred"
        else:
            scale = _SCALES[word]
            ok = self.last in ("ones", "teen", "tens", "hundred") and scale < self.scale and self.current > 0
            if ok:
                self.total += self.current * scale
                self.current, self.scale, self.last = 0, scale, "scale"
        if ok:
            self.words.append(word)
        return ok

    @property
    def value(self) -> int:
        return self.total + self.current


def _render(numbers: list[_Number], unit: str | None) -> list[str] | None:
    """Digits for each number of a run, or None to keep the words. unit: the word right after the run, if it
    is one of _UNITS or am/pm. "seven thirty" is a time, 7:30, unless a non-time unit follows ("two twenty
    rupees")."""
    if (
        (unit is None or unit in _TIME_UNITS or unit == "am/pm")
        and len(numbers) == 2
        and len(numbers[0].words) == 1
        and 1 <= numbers[0].value <= 12
        and (numbers[1].words[0] in _TENS or numbers[1].words[0] in _TEENS)
        and 10 <= numbers[1].value <= 59
    ):
        return [f"{numbers[0].value}:{numbers[1].value:02d}"]
    if len(numbers) == 1 and len(numbers[0].words) == 1 and numbers[0].value < 10 and unit is None:
        return None
    return [str(n.value) for n in numbers]


def number_words_to_digits(text: str) -> str:
    words = list(_WORD.finditer(text))
    out: list[str] = []
    position = 0
    i = 0
    while i < len(words):
        if words[i].group().lower() not in _NUMBER_WORDS:
            i += 1
            continue
        # The run of number words starting here, joined only by spaces or hyphens ("and" inside a number).
        start, end = i, i
        numbers = [_Number()]
        boundaries = [start]  # index of the first word of each number
        while end < len(words):
            word = words[end].group().lower()
            if end > start and not _JOIN.fullmatch(text[words[end - 1].end() : words[end].start()]):
                break
            if word == "and" and numbers[-1].last in ("hundred", "scale") and end + 1 < len(words):
                following = words[end + 1].group().lower()
                if following in _ONES or following in _TEENS or following in _TENS:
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
        if end > start and words[end - 1].group().lower() == "and":
            end -= 1
        if end == start:  # "hundred" or a scale word on its own
            i += 1
            continue
        after = _UNIT_AFTER.match(text, words[end - 1].end())
        unit = None if after is None else "am/pm" if after.group("time") else after.group("unit").lower()
        rendered = _render(numbers, unit) if numbers[0].words else None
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


def normalize_numbers(text: str) -> str:
    text = number_words_to_digits(text)
    text = _DEVANAGARI_AM_PM.sub(lambda m: f"{m.group(1)} {'p' if m.group(2) == 'पी' else 'a'}m", text)
    text = _AM_PM.sub(_am_pm, text)
    text = _ON_THE_HOUR_BAJE.sub(lambda m: str(int(m.group(1))), text)
    return _GROUPED.sub(lambda m: m.group().replace(",", ""), text)
