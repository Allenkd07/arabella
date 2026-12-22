"""Simulates the router (app/stt/router.py) offline from cached runs, at no cost.

A route table maps a clip's language to run labels in order of preference, e.g.
"hi=sarvam-saaras-v4-codemix>gemini-gemini-3.5-transcribe-live-verbatim, *=sarvam-saaras-v4-transcribe".
Each clip takes the transcript of the first label in its route that has a usable one (cached, of the clip's current
audio): a label with none stands for an engine that failed on that clip, so the next one takes over, as the live
router falls back. The route is picked as the live router picks it from a clip's language hint: a single-language
tag ("hi") uses its own route, code-switched tags ("hi-en") and languages without a route use "*".
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from app.stt.router import parse_routes, route_key
from evaluation.dataset import Clip
from evaluation.runner import Transcript


@dataclass
class Routed:
    transcripts: dict[str, Transcript]  # clip id -> the transcript chosen; each keeps the label it came from
    used: dict[str, int] = field(default_factory=dict)  # run label -> clips taken from it
    fallbacks: list[str] = field(default_factory=list)  # clips that skipped the first label of their route


def parse(spec: str) -> dict[str, list[str]]:
    """Route table of run labels. Raises ValueError."""
    return parse_routes(spec, names=None, setting="--route")


def simulate(
    routes: dict[str, list[str]],
    clips: list[Clip],
    audio_hashes: dict[str, str],
    load: Callable[[str, str], Transcript | None],
    language_codes: Callable[[str], list[str]],
) -> Routed:
    """load(label, clip_id) returns a cached transcript or None; language_codes(tag) is the clip's language hint."""
    routed = Routed(transcripts={})
    for clip in clips:
        chain = routes[route_key(language_codes(clip.language), routes)]
        for position, label in enumerate(chain):
            transcript = load(label, clip.id)
            if transcript is not None and transcript.audio_sha256 == audio_hashes.get(clip.id):
                routed.transcripts[clip.id] = transcript
                routed.used[label] = routed.used.get(label, 0) + 1
                if position:
                    routed.fallbacks.append(clip.id)
                break
    return routed
