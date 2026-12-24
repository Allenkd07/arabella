"""Evaluation harness CLI. Run from backend/ with the venv active:

  python -m evaluation add ~/Desktop/clip.m4a --id hinglish-01 --lang hi-en --ref "kal meeting hai at 5 pm"
  python -m evaluation run                      # transcribe new clips with the configured provider (uses quota)
  python -m evaluation score [LABEL ...]        # score cached transcripts; no quota
  python -m evaluation score --breakdown        # also: format errors vs wrong words, English vs Indian words
  python -m evaluation score --route 'hi=RUN_A>RUN_B,*=RUN_C'   # simulate the router from cached runs; no quota
  python -m evaluation show CLIP_ID [LABEL]     # reference vs hypothesis for one clip

Your own audio: import a folder into a workspace of its own, then pass the same --data to every command.

  python -m evaluation import ~/calls --data ~/calls-eval --lang hi-en
  python -m evaluation run --data ~/calls-eval
  python -m evaluation score --data ~/calls-eval --breakdown
"""

import argparse
import asyncio
import shlex
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from app.postprocess import pipeline
from app.stt.base import SAMPLE_RATE, SpeechToTextError
from evaluation import routing
from evaluation.breakdown import explain
from evaluation.confidence import render_ranges, render_recommendation
from evaluation.dataset import DATA_DIR, MANIFEST, add_clip, audio_hash, load_manifest, read_pcm
from evaluation.importer import import_folder
from evaluation.metrics import count_errors, normalize
from evaluation.report import (
    PRICES_INR_PER_MIN,
    best_reference,
    render,
    render_breakdown,
    render_speed_cost,
    score,
    speed_cost,
)
from evaluation.runner import RESULTS_DIR, Transcript, load_result, run


@dataclass(frozen=True)
class Workspace:
    """Where clips, their manifest and cached transcripts live: the built-in reference set, or a --data folder."""

    data_dir: Path
    results_dir: Path

    @property
    def manifest(self) -> Path:
        return self.data_dir / MANIFEST.name

    @property
    def data_flag(self) -> str:
        """" --data DIR" for hints about the next command; empty for the built-in set."""
        return "" if self.data_dir == DATA_DIR else f" --data {shlex.quote(str(self.data_dir))}"

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Workspace":
        if not args.data:
            return cls(DATA_DIR, RESULTS_DIR)
        data_dir = Path(args.data).expanduser().resolve()
        return cls(data_dir, data_dir / "results")


def _audio_info(clips, workspace: Workspace) -> dict[str, tuple[str, float]]:
    """Clip id -> (hash of its current audio, its length in seconds)."""
    info = {}
    for clip in clips:
        pcm = read_pcm(workspace.data_dir / clip.audio)
        info[clip.id] = (audio_hash(pcm), len(pcm) / (SAMPLE_RATE * 2))
    return info


def _price(value: str) -> tuple[str, float]:
    name, sep, amount = value.partition("=")
    try:
        if not sep or not name:
            raise ValueError
        return name, float(amount)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected ENGINE=₹ per minute, e.g. gemini=0.5; got {value!r}") from None


def _labels(given: list[str], workspace: Workspace) -> list[str]:
    if given:
        return given
    results = workspace.results_dir
    found = sorted(p.name for p in results.iterdir() if p.is_dir()) if results.exists() else []
    if not found:
        sys.exit(f"No runs yet. Transcribe the clips first: python -m evaluation run{workspace.data_flag}")
    return found


def _postprocessed(transcript: Transcript, clean: str) -> Transcript:
    """Applies clean-up steps ("mixed", "mixed,numbers") to a cached raw transcript, segment by segment as
    the live route does."""
    transform = pipeline(clean.split(","))
    return replace(
        transcript,
        hypothesis=" ".join(transform(s.text) for s in transcript.segments),
        unfinished_interim=transform(transcript.unfinished_interim) if transcript.unfinished_interim else "",
    )


def _clean_spec(value: str) -> str:
    try:
        pipeline(value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def cmd_add(args: argparse.Namespace) -> None:
    workspace = Workspace.from_args(args)
    workspace.data_dir.mkdir(parents=True, exist_ok=True)
    clip = add_clip(
        Path(args.source).expanduser(), clip_id=args.id, language=args.lang, reference=args.ref, manifest=workspace.manifest
    )
    print(f"Added {clip.id} ({clip.language}) -> {workspace.data_dir / clip.audio}")


def cmd_import(args: argparse.Namespace) -> None:
    workspace = Workspace.from_args(args)
    workspace.data_dir.mkdir(parents=True, exist_ok=True)
    result = import_folder(
        Path(args.folder).expanduser(),
        workspace.manifest,
        language=args.lang,
        on_progress=lambda clip_id, status: print(f"  {clip_id}: {status}", flush=True),
    )
    print(f"\nAdded {len(result.added)}, already imported {len(result.skipped)}, failed {len(result.failed)}.")
    for name, reason in result.failed.items():
        print(f"  {name}: {reason}")
    if result.failed:
        print("Fix these and run the same import again; imported clips are kept.")
    if result.added or result.skipped:
        print(f"Transcribe with: python -m evaluation run{workspace.data_flag}")
    if result.failed:
        sys.exit(1)


def clip_language_codes(tag: str) -> list[str]:
    """Language hint for a clip's tag: "hi" -> ["hi-IN"]. Code-switched tags ("hi-en") get none, since the
    engines take one language: they detect it themselves."""
    tag = tag.strip().lower()
    return [] if "-" in tag or not tag else [f"{tag}-IN"]


def cmd_run(args: argparse.Namespace) -> None:
    from app.stt.factory import build_engine, engine_label

    workspace = Workspace.from_args(args)
    clips = load_manifest(workspace.manifest)
    if args.clip:
        clips = [c for c in clips if c.id in set(args.clip)]
    if not clips:
        sys.exit("No clips to run. Add some with: python -m evaluation add")
    label = args.label or engine_label(per_clip_language=args.clip_language)
    print(f"Run label: {label}")
    # One engine per language hint; without --clip-language a single group using STT_LANGUAGES.
    groups: dict[tuple[str, ...] | None, list] = {}
    for clip in clips:
        groups.setdefault(tuple(clip_language_codes(clip.language)) if args.clip_language else None, []).append(clip)
    problems = []
    for codes, group in groups.items():
        if codes is not None:
            print(f"Language hint {', '.join(codes) or 'none (automatic detection)'}:")
        try:
            # Raw output is cached; clean-up is scored offline with --clean.
            provider = build_engine(None if codes is None else list(codes))
        except (RuntimeError, ValueError) as exc:  # e.g. GEMINI_API_KEY is not set, or a bad STT_ROUTES
            sys.exit(f"Can't start the provider: {exc}. Set it in backend/.env.")
        try:
            asyncio.run(
                run(
                    provider,
                    group,
                    label=label,
                    data_dir=workspace.data_dir,
                    results_dir=workspace.results_dir,
                    realtime=not args.fast,
                    force=args.force,
                    on_progress=lambda clip_id, status: print(f"  {clip_id}: {status}", flush=True),
                )
            )
        except SpeechToTextError as exc:
            problems.append(str(exc))
        del provider  # a local model is freed before the next group loads its own
    if problems:
        # Finished clips are cached, so a re-run only retries the failed ones (--clip skips one that always fails).
        sys.exit(f"Stopped: {'; '.join(problems)} (see the log for details). Finished clips are saved; run again to retry.")
    print(f"\nScore it with: python -m evaluation score {label}{workspace.data_flag}")


def cmd_score(args: argparse.Namespace) -> None:
    workspace = Workspace.from_args(args)
    clips = load_manifest(workspace.manifest)
    if not clips:
        sys.exit("No clips in the manifest yet.")
    info = _audio_info(clips, workspace)
    hashes = {clip_id: digest for clip_id, (digest, _) in info.items()}
    durations = {clip_id: seconds for clip_id, (_, seconds) in info.items()}
    prices = {**PRICES_INR_PER_MIN, **dict(args.price)}
    reports, costs = [], []
    # Runs are compared like with like: engines' own text, then each clean-up.
    versions: dict[str, list] = {"the engines' own text": []} | {f"after clean-up {c}": [] for c in args.clean}
    runs = [(label, {c.id: t for c in clips if (t := load_result(label, c.id, workspace.results_dir))})
            for label in (_labels(args.labels, workspace) if args.labels or not args.route else [])]
    legend = []
    for number, routes in enumerate(args.route, 1):
        label = f"route-{number}"
        routed = _simulate_route(routes, clips, hashes, workspace)
        runs.append((label, routed.transcripts))
        legend.append(f"{label}: " + ", ".join(f"{lang}={'>'.join(chain)}" for lang, chain in routes.items()))
        legend.append("  clips from " + (", ".join(f"{run} {n}" for run, n in routed.used.items()) or "no run"))
        if routed.fallbacks:
            legend.append(f"  fell back (no usable transcript from the first run) on: {', '.join(routed.fallbacks)}")
    for label, transcripts in runs:
        reports.append(score(label, clips, transcripts, hashes))
        versions["the engines' own text"].append(reports[-1])
        costs.append(speed_cost(reports[-1], transcripts, durations, prices))
        for clean in args.clean:
            processed = {clip_id: _postprocessed(t, clean) for clip_id, t in transcripts.items()}
            reports.append(score(f"{label} +{clean}", clips, processed, hashes))
            versions[f"after clean-up {clean}"].append(reports[-1])
    if legend:
        print("\n".join(legend) + "\n")
    print(render(reports, clips))
    print("\n" + render_ranges(reports, sorted({c.language for c in clips})))
    if len(runs) > 1:
        for title, compared in versions.items():
            print("\n" + render_recommendation(title, compared, clips))
    print("\n" + render_speed_cost(costs))
    if args.breakdown:
        for report in reports:
            print("\n" + render_breakdown(report, clips))


def _route_spec(value: str) -> dict[str, list[str]]:
    try:
        return routing.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _simulate_route(routes, clips, hashes, workspace: Workspace) -> routing.Routed:
    known = set(_labels([], workspace))
    if unknown := sorted({label for chain in routes.values() for label in chain} - known):
        raise ValueError(f"--route names run(s) with no cached transcripts: {', '.join(unknown)}; runs: {', '.join(sorted(known))}")
    return routing.simulate(
        routes, clips, hashes, lambda label, clip_id: load_result(label, clip_id, workspace.results_dir), clip_language_codes
    )


def cmd_show(args: argparse.Namespace) -> None:
    workspace = Workspace.from_args(args)
    clip = next((c for c in load_manifest(workspace.manifest) if c.id == args.clip_id), None)
    if clip is None:
        sys.exit(f"No clip {args.clip_id!r} in the manifest")
    print(f"{clip.id} ({clip.language})\n  reference : {normalize(clip.reference)}")
    for alternative in clip.alternatives:
        print(f"  alternative: {normalize(alternative)}")
    current = audio_hash(read_pcm(workspace.data_dir / clip.audio))
    for label in _labels([args.label] if args.label else [], workspace):
        transcript = load_result(label, clip.id, workspace.results_dir)
        if transcript is None:
            print(f"  {label}: not transcribed")
            continue
        if transcript.audio_sha256 != current:
            print(f"  {label}: transcript is of an older recording; run again to update")
            continue
        for name, shown in [(label, transcript)] + [(f"{label} +{c}", _postprocessed(transcript, c)) for c in args.clean]:
            reference = best_reference(clip, shown.delivered)
            counts = count_errors(reference, shown.delivered)
            if reference == clip.reference:
                against = ""
            elif reference in clip.alternatives:
                against = "  (scored against the alternative)"
            else:
                against = f"  (scored word by word against the reference and its alternatives)\n    against   : {reference}"
            print(f"  {name}: WER {counts.wer:.1%}  CER {counts.cer:.1%}{against}\n    hypothesis: {normalize(shown.delivered)}")
            why, errors = explain(reference, shown.delivered)
            if why.edits:
                print(
                    f"    edits: {why.number} number, {why.script} script, {why.spelling} spelling, {why.spacing} spacing, "
                    f"{why.other_script} other script, {why.wrong} wrong"
                )
            for error in errors:
                print(f"      {error.kind:<12} {error.reference or '(nothing)'} -> {error.hypothesis or '(nothing)'}")
        if transcript.unfinished_interim:
            print(f"    left unfinished (scored, as the app keeps it): {transcript.unfinished_interim}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description="Arabella evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data", metavar="DIR",
        help="workspace folder for your own clips (manifest.jsonl, clips/, results/); default: the built-in set",
    )

    add = sub.add_parser("add", parents=[common], help="add a recording and its correct transcript to the reference set")
    add.add_argument("source", help="audio file (m4a, mp3, wav, … anything macOS can read)")
    add.add_argument("--id", required=True, help="short unique id, e.g. hinglish-01")
    add.add_argument("--lang", required=True, help="language tag: hi, ml, en, hi-en, ml-en, …")
    add.add_argument("--ref", required=True, help="the correct transcript")
    add.set_defaults(func=cmd_add)

    imp = sub.add_parser(
        "import", parents=[common],
        help="add a folder of recordings with transcripts.csv/.tsv (file, reference, language) or a .txt per recording",
    )
    imp.add_argument("folder")
    imp.add_argument("--lang", help="language tag for clips without a language column, e.g. hi-en")
    imp.set_defaults(func=cmd_import)

    run_p = sub.add_parser("run", parents=[common], help="transcribe clips with the configured provider and cache the results")
    run_p.add_argument("--label", help="name for this run (default: provider-model)")
    run_p.add_argument("--clip", nargs="*", help="only these clip ids")
    run_p.add_argument("--force", action="store_true", help="re-transcribe clips that are already cached")
    run_p.add_argument("--fast", action="store_true", help="send audio faster than real time")
    run_p.add_argument(
        "--clip-language", action="store_true",
        help="tell the engine each clip's language (hi -> hi-IN; code-switched tags like hi-en: automatic) "
        "instead of STT_LANGUAGES; cached under a label ending in -cliplang",
    )
    run_p.set_defaults(func=cmd_run)

    score_p = sub.add_parser("score", parents=[common], help="WER/CER per language for one or more run labels (default: all)")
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
    score_p.add_argument(
        "--price", action="append", default=[], type=_price, metavar="ENGINE=INR",
        help="₹ per audio minute for an engine (gemini, sarvam, whisper) or a full run label; repeatable",
    )
    score_p.add_argument(
        "--route", action="append", default=[], type=_route_spec, metavar="TABLE",
        help="also score a simulated router built from cached runs, e.g. "
        "'hi=sarvam-saaras-v4-codemix>gemini-gemini-3.5-transcribe-live-verbatim,*=sarvam-saaras-v4-transcribe': "
        "each clip takes the first run in its language's route with a transcript of it (no quota); repeatable. "
        "With --route and no labels, only the routes are scored",
    )
    score_p.set_defaults(func=cmd_score)

    show = sub.add_parser("show", parents=[common], help="compare reference and hypothesis for one clip")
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
