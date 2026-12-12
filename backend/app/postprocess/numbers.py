"""One format for numbers the engine already wrote as digits.

Gemini turns spoken numbers into digits itself ("साढ़े तीन बजे" -> "3:30 बजे", "two thousand five hundred"
-> "2500"), but formats them inconsistently. This makes the format uniform:

  5:00 p.m. / 5 PM / 5pm  -> 5 pm        7:30 A.M. -> 7:30 am      5:00 बजे -> 5 बजे
  2,500 / 2,50,000        -> 2500 / 250000
"""

import re

# A clock time with am/pm. The final dot of "p.m." is kept when it also ends the sentence.
_AM_PM = re.compile(
    r"(?<![\d:.])(\d{1,2})(?::(\d{2}))?\s?([ap])\.?\s?m\b(?:\.(?!\s+(?-i:[A-Z])|\s*$))?",
    re.IGNORECASE,
)
_ON_THE_HOUR_BAJE = re.compile(r"(?<![\d:.])(\d{1,2}):00(?=\s*बजे)")
# Western (2,500,000) or Indian (2,50,000) digit grouping; lists such as "1,2,3" do not match.
_GROUPED = re.compile(r"(?<![\d,])(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?![\d,]|\.\d)")


def _am_pm(match: re.Match[str]) -> str:
    hour, minutes, half = match.group(1), match.group(2), match.group(3).lower()
    if not 1 <= int(hour) <= 12 or (minutes is not None and int(minutes) > 59):
        return match.group()
    clock = str(int(hour)) if minutes in (None, "00") else f"{int(hour)}:{minutes}"
    return f"{clock} {half}m"


def normalize_numbers(text: str) -> str:
    text = _AM_PM.sub(_am_pm, text)
    text = _ON_THE_HOUR_BAJE.sub(lambda m: str(int(m.group(1))), text)
    return _GROUPED.sub(lambda m: m.group().replace(",", ""), text)
