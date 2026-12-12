"""Deterministic clean-up of engine output, applied the same way to every speech-to-text engine."""

from collections.abc import Callable

from app.postprocess.script import to_mixed_script

# TRANSCRIPT_SCRIPT values: "as_is" leaves the engine's text untouched.
TRANSFORMS: dict[str, Callable[[str], str]] = {
    "as_is": lambda text: text,
    "mixed": to_mixed_script,
}


def get_transform(script: str) -> Callable[[str], str]:
    try:
        return TRANSFORMS[script]
    except KeyError:
        raise ValueError(f"Unknown transcript script {script!r}; expected one of {sorted(TRANSFORMS)}") from None
