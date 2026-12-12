"""Deterministic clean-up of engine output, applied the same way to every speech-to-text engine.

A clean-up is a pipeline of named steps, applied in the order of STEPS.
"""

from collections.abc import Callable, Iterable

from app.postprocess.numbers import normalize_numbers
from app.postprocess.script import to_mixed_script

STEPS: dict[str, Callable[[str], str]] = {
    "mixed": to_mixed_script,  # TRANSCRIPT_SCRIPT=mixed
    "numbers": normalize_numbers,  # TRANSCRIPT_NUMBERS=normalized
}


def pipeline(steps: Iterable[str]) -> Callable[[str], str]:
    """One function running the named steps in STEPS order, whatever order they are given in."""
    wanted = set(steps)
    if unknown := wanted - STEPS.keys():
        raise ValueError(f"Unknown clean-up step(s) {sorted(unknown)}; expected some of {list(STEPS)}")
    functions = [fn for name, fn in STEPS.items() if name in wanted]

    def run(text: str) -> str:
        for fn in functions:
            text = fn(text)
        return text

    return run
