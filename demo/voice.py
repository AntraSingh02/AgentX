"""Stretch demo: stream speech (Whisper/STT or simulated typing) word-by-word into Anticipator."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "ps1-anticipatory-commerce"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KIT_DIR))

import evaluate  # noqa: E402
from anticipator.agent import Agent  # noqa: E402


def stream_words(words, delay: float = 0.25, tau: float = 0.83) -> None:
    tools = evaluate.Tools()
    agent = Agent(tools, tau=tau)
    agent.start("voice-demo")
    committed = None

    print(f"\nStreaming {len(words)} words (tau={tau})...\n")
    for idx, w in enumerate(words, 1):
        out = agent.observe(w) or {}
        filters = out.get("filters", {})
        conf = out.get("confidence", 0.0)
        commit_id = out.get("commit")
        status = f"COMMIT -> {commit_id}" if commit_id else ("WAIT (pending)" if agent.state.pending_cue else "WAIT")
        print(f"[{idx:2d}] {w:14s} | conf={conf:.2f} | {status:20s} | filters={filters}")
        if commit_id and committed is None:
            committed = commit_id
        if delay > 0:
            time.sleep(delay)

    final_id = agent.finish()
    print(f"\nFinal verified product: {final_id} (early commit={committed}, searches={tools.searches})")


def transcribe_mic_whisper(duration: int = 6, model_size: str = "base") -> str:
    """Optional live microphone transcription using sounddevice + faster-whisper/openai-whisper."""
    try:
        import sounddevice as sd
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install sounddevice + numpy for live mic capture, or use --text.") from exc

    sr = 16000
    print(f"Recording for {duration}s... Speak your shopping request now.")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio_1d = np.squeeze(audio)

    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_1d, language="en")
        return " ".join(seg.text.strip() for seg in segments).strip()
    except ImportError:
        import whisper
        model = whisper.load_model(model_size)
        res = model.transcribe(audio_1d, fp16=False)
        return res.get("text", "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Live/simulated voice streaming demo for Anticipator.")
    ap.add_argument("--text", help="Simulated transcript to stream word-by-word")
    ap.add_argument("--mic", action="store_true", help="Record from microphone using Whisper STT")
    ap.add_argument("--duration", type=int, default=6, help="Mic recording duration in seconds")
    ap.add_argument("--delay", type=float, default=0.2, help="Delay between streamed words (seconds)")
    ap.add_argument("--tau", type=float, default=0.83, help="Commit confidence threshold")
    args = ap.parse_args()

    if args.mic:
        transcript = transcribe_mic_whisper(duration=args.duration)
        print(f"Transcribed: {transcript}")
    else:
        transcript = args.text or "black running shoes size nine under two thousand"

    stream_words(transcript.split(), delay=args.delay, tau=args.tau)


if __name__ == "__main__":
    main()
