"""Word and character error rates, with normalization that works for Indic scripts."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercases, drops punctuation (including the danda । and ॥) and collapses whitespace.

    NFC first, so the same Devanagari or Malayalam syllable typed two ways compares equal. Combining marks
    (matras, viramas) are category M, not P, so they survive. Devanagari nukta and chandrabindu are
    spelling variants that engines and people use inconsistently (ज़्यादा/ज्यादा, माँ/मां), so they are
    folded away rather than scored as errors.
    """
    decomposed = unicodedata.normalize("NFD", text).replace("\u093c", "").replace("\u0901", "\u0902")
    text = unicodedata.normalize("NFC", decomposed).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return _SPACES.sub(" ", text).strip()


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance: substitutions + deletions + insertions."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_item != hyp_item),  # substitution or match
                )
            )
        previous = current
    return previous[-1]


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> list[tuple[int | None, int | None]]:
    """One minimal edit alignment as (reference index, hypothesis index) pairs in reading order. A pair of
    equal words is a match; a None side is an insertion or deletion. Non-matches number edit_distance()."""
    rows, cols = len(reference), len(hypothesis)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        for j in range(cols + 1):
            if i == 0 or j == 0:
                cost[i][j] = i + j
            else:
                cost[i][j] = min(
                    cost[i - 1][j] + 1,
                    cost[i][j - 1] + 1,
                    cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                )
    pairs: list[tuple[int | None, int | None]] = []
    i, j = rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


@dataclass(frozen=True)
class ErrorCounts:
    """Edits and reference length; summed across clips so rates are corpus-level, not averaged per clip."""

    word_edits: int = 0
    words: int = 0
    char_edits: int = 0
    chars: int = 0

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.word_edits + other.word_edits,
            self.words + other.words,
            self.char_edits + other.char_edits,
            self.chars + other.chars,
        )

    @property
    def wer(self) -> float:
        return self.word_edits / self.words if self.words else 0.0

    @property
    def cer(self) -> float:
        return self.char_edits / self.chars if self.chars else 0.0


def count_errors(reference: str, hypothesis: str) -> ErrorCounts:
    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    # CER ignores spaces: word boundaries are already scored by WER, and Indic segmentation varies.
    ref_chars, hyp_chars = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    return ErrorCounts(
        word_edits=edit_distance(ref_words, hyp_words),
        words=len(ref_words),
        char_edits=edit_distance(ref_chars, hyp_chars),
        chars=len(ref_chars),
    )
