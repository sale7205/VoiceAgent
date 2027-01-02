#!/usr/bin/env python3
"""Step 6: turn text into speech with your fine-tuned voice.

    python speak.py --text "Hello from my own voice."
    python speak.py --file script.txt --out talk.wav
    python speak.py                      (type lines, get a WAV for each)
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))


def find_model(given):
    if given:
        if not (given / "config.json").exists():
            sys.exit(f"{given} is not a model folder: it has no config.json.")
        return given
    found = sorted(p.parent for p in (ROOT / "models").glob("*/config.json"))
    if len(found) != 1:
        names = ", ".join(p.name for p in found) or "none"
        sys.exit(f"Choose a voice with --model models/NAME (found: {names}).")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="Fine-tuned model folder (default: the only one in models/)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text")
    source.add_argument("--file", type=Path, help="Text file to read aloud")
    parser.add_argument("--out", type=Path, default=Path("speech.wav"))
    parser.add_argument("--seed", type=int, default=42, help="Change this to get a different take (default: 42)")
    parser.add_argument("--device", help="cuda:0, mps or cpu (default: the best one available)")
    args = parser.parse_args()
    if args.file is not None:
        if not args.file.is_file():
            sys.exit(
                f"Input text file not found: {args.file}. Check the --file path and try again."
            )
        try:
            text = args.file.read_text(encoding="utf-8")
        except OSError as exc:
            sys.exit(f"Could not read --file {args.file}: {exc}. Check the file path.")
    else:
        text = args.text
    model = find_model(args.model)
    if text is not None and not text.strip():
        sys.exit("There is no text to speak.")

    from audiocodex_speech import chunks, load_model, render

    def speak(words, dest):
        render(tts, [c for line in words.splitlines() for c in chunks(line)], dest, args.seed)

    print(f"Loading {model}...", flush=True)
    tts = load_model(model, args.device)
    if text is not None:
        speak(text, args.out)
        return
    print("Type a line and press Enter. An empty line quits.")
    count = 0
    while line := input("> ").strip():
        count += 1
        speak(line, args.out.with_name(f"{args.out.stem}-{count:03d}.wav"))


if __name__ == "__main__":
    main()
