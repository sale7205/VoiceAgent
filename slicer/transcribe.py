#!/usr/bin/env python3
"""Step 1: convert raw recordings to 24 kHz mono WAV and get word-level timestamps.

Reads every audio file in recordings/ and writes data/aligned/<name>.wav plus
data/aligned/<name>.words.json, which slice_dataset.py turns into training clips.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUDIO_TYPES = {".wav", ".m4a", ".mp3", ".flac", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".mp4", ".mov"}


def safe_name(path):
    return re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_") or "recording"


def find_recordings(folder):
    found = {}
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.suffix.lower() not in AUDIO_TYPES or path.name.startswith("."):
            continue
        name = safe_name(path)
        if name in found:
            sys.exit(f"'{path.name}' and '{found[name].name}' would both be called '{name}'. Rename one of them.")
        found[name] = path
    return found


def convert(source, dest):
    """Level the loudness and remove low rumble. No denoising, which would alter the voice."""
    temp = dest.with_name(dest.stem + ".part.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-vn",
                    "-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11",
                    "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(temp)], check=True)
    temp.replace(dest)


def load_for_whisper(wav):
    """Decode with ffmpeg, since faster-whisper's own decoder breaks with some PyAV versions."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype=np.float32)


def transcribe(model, wav, language):
    segments, _ = model.transcribe(load_for_whisper(wav), language=language, word_timestamps=True, vad_filter=True,
                                   condition_on_previous_text=False, beam_size=5)
    return [dict(start=round(s.start, 3), end=round(s.end, 3), text=s.text.strip(),
                 words=[dict(word=w.word, start=round(w.start, 3), end=round(w.end, 3),
                             prob=round(w.probability, 3)) for w in s.words or []])
            for s in segments]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, default=ROOT / "recordings")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default="small.en",
                        help="Whisper model. medium.en or large-v3 are slower and make fewer mistakes (default: %(default)s)")
    parser.add_argument("--language", default="en")
    parser.add_argument("--force", action="store_true", help="Redo recordings that were already transcribed")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is missing. Install it first: 'brew install ffmpeg' on macOS, "
                 "'sudo apt install ffmpeg' on Linux, 'winget install ffmpeg' on Windows.")
    recordings = find_recordings(args.recordings)
    if not recordings:
        sys.exit(f"No audio found in {args.recordings}. Put your voice recordings there first.")

    aligned = args.data / "aligned"
    aligned.mkdir(parents=True, exist_ok=True)
    model = None
    for name, source in recordings.items():
        wav, words = aligned / f"{name}.wav", aligned / f"{name}.words.json"
        if words.exists() and wav.exists() and not args.force:
            print(f"{source.name}: already transcribed, skipping")
            continue
        print(f"{source.name}: converting and transcribing...", flush=True)
        convert(source, wav)
        if model is None:
            from faster_whisper import WhisperModel
            model = WhisperModel(args.model, device="auto", compute_type="auto")
        segments = transcribe(model, wav, args.language)
        words.write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {sum(len(s['words']) for s in segments)} words -> {words}", flush=True)
    print("\nNext: python slicer/slice_dataset.py")


if __name__ == "__main__":
    main()
