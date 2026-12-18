"""Evaluation harness CLI. Run from backend/ with the venv active:

  python -m evaluation add ~/Desktop/clip.m4a --id hinglish-01 --lang hi-en --ref "kal meeting hai at 5 pm"
  python -m evaluation run                      # transcribe new clips with the configured provider (uses quota)
  python -m evaluation score [LABEL ...]        # score cached transcripts; no quota
  python -m evaluation score --breakdown        # also: format errors vs wrong words, English vs Indian words
  python -m evaluation show CLIP_ID [LABEL]     # reference vs hypothesis for one clip
"""

import argparse
import asyncio
import sys
from dataclasses import replace
from pathlib import Path

from app.postprocess import pipeline
from app.stt.base import SpeechToTextError
from evaluation.breakdown import explain
from evaluation.dataset import DATA_DIR, add_clip, audio_hash, load_manifest, read_pcm
from evaluation.metrics import count_errors, normalize
from evaluation.report import render, render_breakdown, score
from evaluation.runner import RESULTS_DIR, Transcript, load_result, run


def _default_label() -> str:
    """Every setting that changes the provider's output is in the label, so a config change never reuses old results."""
    from app.core.config import get_settings

    settings = get_settings()
    label = f"{settings.stt_provider}-{settings.gemini_model}-{settings.stt_mode.lower()}"
    if settings.language_codes:
        label += "-" + "_".join(settings.language_codes)
    return label


def _audio_hashes(clips) -> dict[str, str]:
    return {clip.id: audio_hash(read_pcm(DATA_DIR / clip.audio)) for clip in clips}


def _labels(given: list[str]) -> list[str]:
    if given:
        return given
    found = sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir()) if RESULTS_DIR.exists() else []
    if not found:
        sys.exit("No runs yet. Transcribe the clips first: python -m evaluation run")
    return found


def _postprocessed(transcript: Transcript, clean: str) -> Transcript:
    """Applies clean-up steps ("mixed", "mixed,numbers") to a cached raw transcript, segment by segment as
    the live route does."""
    transform = pipeline(clean.split(","))
    return replace(transcript, hypothesis=" ".join(transform(s.text) for s in transcript.segments))


def _clean_spec(value: str) -> str:
    try:
        pipeline(value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def cmd_add(args: argparse.Namespace) -> None:
    clip = add_clip(Path(args.source).expanduser(), clip_id=args.id, language=args.lang, reference=args.ref)
    print(f"Added {clip.id} ({clip.language}) -> data/{clip.audio}")


def cmd_run(args: argparse.Namespace) -> None:
    from app.stt.factory import build_engine

    clips = load_manifest()
    if args.clip:
        clips = [c for c in clips if c.id in set(args.clip)]
    if not clips:
        sys.exit("No clips to run. Add some with: python -m evaluation add")
    label = args.label or _default_label()
    print(f"Run label: {label}")
    try:
        provider = build_engine()  # raw output is cached; clean-up is scored offline with --clean
    except RuntimeError as exc:  # e.g. GEMINI_API_KEY is not set
        sys.exit(f"Can't start the provider: {exc}. Set it in backend/.env.")
    try:
        asyncio.run(
            run(
                provider,
                clips,
                label=label,
                realtime=not args.fast,
                force=args.force,
                on_progress=lambda clip_id, status: print(f"  {clip_id}: {status}", flush=True),
            )
        )
    except SpeechToTextError as exc:
        # Clips finished before the failure are cached, so re-running continues from here.
        sys.exit(f"Stopped: {exc} (see the log for details). Finished clips are saved; run again to continue.")
    print(f"\nScore it with: python -m evaluation score {label}")


def cmd_score(args: argparse.Namespace) -> None:
    clips = load_manifest()
    if not clips:
        sys.exit("No clips in the manifest yet.")
    hashes = _audio_hashes(clips)
    reports = []
    for label in _labels(args.labels):
        transcripts = {c.id: t for c in clips if (t := load_result(label, c.id))}
        reports.append(score(label, clips, transcripts, hashes))
        for clean in args.clean:
            processed = {clip_id: _postprocessed(t, clean) for clip_id, t in transcripts.items()}
            reports.append(score(f"{label} +{clean}", clips, processed, hashes))
    print(render(reports, clips))
    if args.breakdown:
        for report in reports:
            print("\n" + render_breakdown(report, clips))


def cmd_show(args: argparse.Namespace) -> None:
    clip = next((c for c in load_manifest() if c.id == args.clip_id), None)
    if clip is None:
        sys.exit(f"No clip {args.clip_id!r} in the manifest")
    print(f"{clip.id} ({clip.language})\n  reference : {normalize(clip.reference)}")
    current = audio_hash(read_pcm(DATA_DIR / clip.audio))
    for label in _labels([args.label] if args.label else []):
        transcript = load_result(label, clip.id)
        if transcript is None:
            print(f"  {label}: not transcribed")
            continue
        if transcript.audio_sha256 != current:
            print(f"  {label}: transcript is of an older recording; run again to update")
            continue
        for name, shown in [(label, transcript)] + [(f"{label} +{c}", _postprocessed(transcript, c)) for c in args.clean]:
            counts = count_errors(clip.reference, shown.hypothesis)
            print(f"  {name}: WER {counts.wer:.1%}  CER {counts.cer:.1%}\n    hypothesis: {normalize(shown.hypothesis)}")
            why, errors = explain(clip.reference, shown.hypothesis)
            if why.edits:
                print(f"    edits: {why.number} number, {why.script} script, {why.spacing} spacing, {why.wrong} wrong")
            for error in errors:
                print(f"      {error.kind:<8} {error.reference or '(nothing)'} -> {error.hypothesis or '(nothing)'}")
        if transcript.unfinished_interim:
            print(f"    left unfinished: {transcript.unfinished_interim}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description="Arabella evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="add a recording and its correct transcript to the reference set")
    add.add_argument("source", help="audio file (m4a, mp3, wav, … anything macOS can read)")
    add.add_argument("--id", required=True, help="short unique id, e.g. hinglish-01")
    add.add_argument("--lang", required=True, help="language tag: hi, ml, en, hi-en, ml-en, …")
    add.add_argument("--ref", required=True, help="the correct transcript")
    add.set_defaults(func=cmd_add)

    run_p = sub.add_parser("run", help="transcribe clips with the configured provider and cache the results")
    run_p.add_argument("--label", help="name for this run (default: provider-model)")
    run_p.add_argument("--clip", nargs="*", help="only these clip ids")
    run_p.add_argument("--force", action="store_true", help="re-transcribe clips that are already cached")
    run_p.add_argument("--fast", action="store_true", help="send audio faster than real time")
    run_p.set_defaults(func=cmd_run)

    score_p = sub.add_parser("score", help="WER/CER per language for one or more run labels (default: all)")
    score_p.add_argument("labels", nargs="*")
    score_p.add_argument(
        "--clean", action="append", default=[], type=_clean_spec, metavar="STEPS",
        help="also score the cached transcripts after these clean-up steps, e.g. mixed or mixed,numbers "
        "(no quota); repeatable",
    )
    score_p.add_argument(
        "--breakdown", action="store_true",
        help="also show why words were counted wrong: number/script/spacing format vs wrong words, "
        "and wrong words split into English and Indian-language words",
    )
    score_p.set_defaults(func=cmd_score)

    show = sub.add_parser("show", help="compare reference and hypothesis for one clip")
    show.add_argument("clip_id")
    show.add_argument("label", nargs="?")
    show.add_argument("--clean", action="append", default=[], type=_clean_spec, metavar="STEPS")
    show.set_defaults(func=cmd_show)

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
