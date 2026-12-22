"""A Pipecat pipeline whose speech-to-text step is Arabella: prints, for each user turn, the engine that handled it,
the language, how long after the end of speech its text arrived, and the text. Run from backend/:

  python -m pipecat_arabella.demo evaluation/data/clips/hi-en-01.wav evaluation/data/clips/ml-01.wav
  python -m pipecat_arabella.demo --mic     # needs: brew install portaudio && pip install "pipecat-ai[local]"

Files are 16 kHz mono 16-bit WAV (the evaluation clips), played in real time with a pause between them, as if
spoken one after another. Engines and routes come from backend/.env (STT_PROVIDER, STT_ROUTES, TRANSCRIPT_*).
"""

import argparse
import asyncio
import sys
from pathlib import Path

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.workers.runner import WorkerRunner

from app.core.config import get_settings
from app.stt.base import SAMPLE_RATE
from evaluation.dataset import read_pcm
from pipecat_arabella.service import ArabellaSTTService, TurnResult

CHUNK_SEC = 0.02  # what a transport typically delivers
PAUSE_SEC = 1.5  # silence after each file, so the speaker's turn ends
VAD_STOP_SEC = 0.5  # silence that ends a turn


async def _play(worker: PipelineWorker, files: list[Path]) -> None:
    chunk = int(SAMPLE_RATE * 2 * CHUNK_SEC)
    for path in files:
        pcm = read_pcm(path) + bytes(int(SAMPLE_RATE * 2 * PAUSE_SEC))
        for start in range(0, len(pcm), chunk):
            await worker.queue_frame(InputAudioRawFrame(audio=pcm[start:start + chunk], sample_rate=SAMPLE_RATE, num_channels=1))
            await asyncio.sleep(CHUNK_SEC)
    await worker.queue_frame(EndFrame())


async def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m pipecat_arabella.demo", description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="16 kHz mono WAV files to play as speech")
    parser.add_argument("--mic", action="store_true", help="listen to the microphone instead (Ctrl+C to stop)")
    args = parser.parse_args()
    if bool(args.files) == args.mic:
        parser.error("give WAV files or --mic")

    stt = ArabellaSTTService()
    configured = get_settings().stt_provider
    turns = 0

    @stt.event_handler("on_turn_transcribed")
    async def on_turn(_service, turn: TurnResult) -> None:
        nonlocal turns
        turns += 1
        engine = ">".join(turn.engines) or configured
        wait = "-" if turn.seconds_after_speech is None else f"{turn.seconds_after_speech:.1f} s"
        print(
            f"turn {turns}  engine {engine:<8} language {turn.language or '-':<6} text {wait:>6} after speech  "
            f"({turn.audio_seconds:.1f} s audio)\n  {turn.text or '(no text)'}",
            flush=True,
        )

    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=VAD_STOP_SEC)))
    if args.mic:
        try:
            from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
        except ImportError:
            sys.exit('The microphone needs PortAudio: brew install portaudio && pip install "pipecat-ai[local]"')
        transport = LocalAudioTransport(LocalAudioTransportParams(audio_in_enabled=True, audio_in_sample_rate=SAMPLE_RATE))
        pipeline = Pipeline([transport.input(), vad, stt])
    else:
        pipeline = Pipeline([vad, stt])
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE, enable_metrics=True))
    runner = WorkerRunner(handle_sigint=args.mic)
    await runner.add_workers(worker)
    print(f"Speech-to-text: STT_PROVIDER={configured}" + (f", STT_ROUTES={get_settings().stt_routes}" if configured == "router" else ""))
    if args.mic:
        await runner.run()
    else:
        await asyncio.gather(runner.run(), _play(worker, args.files))


if __name__ == "__main__":
    asyncio.run(main())
