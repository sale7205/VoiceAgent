#!/usr/bin/env python3
"""Step 4: package the reviewed clips for training.

Reads data/metadata.csv and writes data/dataset/ (for local training) and
data/voice_dataset.zip (to upload to Kaggle). Both contain your voice: keep them private.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import wave
import zipfile

ROOT = Path(__file__).resolve().parent.parent
DEMO_SCRIPT = ROOT / "examples" / "demo_script.txt"


def read_rows(data):
    meta = data / "metadata.csv"
    if not meta.exists():
        sys.exit(f"{meta} does not exist. Run slicer/slice_dataset.py first.")
    rows, seen = [], set()
    skipped = 0
    with meta.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [key for key in ("filename", "text") if key not in fields]
        if missing:
            sys.exit(f"metadata.csv missing required columns: {', '.join(missing)}")
        for row in reader:
            # DictReader stores unexpected extra columns under the None key.
            if None not in row and not any((value or "").strip() for value in row.values()):
                skipped += 1
                continue
            name, text = Path(row["filename"] or ""), (row["text"] or "").strip()
            if name.parent != Path("clips") or name in seen:
                sys.exit(f"Invalid or duplicate filename in metadata.csv: {name}")
            if not text:
                sys.exit(f"{name} has no text. Fill it in or delete the row.")
            if not (data / name).exists():
                sys.exit(f"{name} is listed in metadata.csv but the file is missing. Delete the row or restore the clip.")
            seen.add(name)
            seconds = wav_seconds(data / name)
            if not 2 <= seconds <= 15:
                sys.exit(f"{name} is {seconds:.1f}s long. Clips must be 2 to 15 seconds.")
            split = (row.get("split") or "").strip().lower()
            if split not in ("", "train", "val"):
                sys.exit(f"{name}: split must be train, val or empty, not '{split}'.")
            rows.append(dict(name=name, text=text, source=row.get("source", ""), seconds=seconds, split=split))
    if not rows:
        if skipped:
            unit = "row" if skipped == 1 else "rows"
            sys.exit(f"No usable clips in metadata.csv. Skipped {skipped} blank {unit}. "
                     "Add filenames and transcripts or run slicer/slice_dataset.py again.")
        sys.exit("metadata.csv has no clip rows. Run slicer/slice_dataset.py first.")
    if len(rows) < 2:
        sys.exit("At least 2 clips are needed: one to train on and one to validate with.")
    return rows


def wav_seconds(path):
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (24000, 2, 1):
            sys.exit(f"{path} must be a 24 kHz, 16-bit, mono WAV.")
        return wav.getnframes() / wav.getframerate()


def assign_splits(rows):
    """Hold out the end of each longer recording, so validation is speech the model never saw."""
    open_rows = [r for r in rows if not r["split"]]
    if not any(r["split"] == "val" for r in rows):
        groups = {}
        for row in open_rows:
            groups.setdefault(row["source"], []).append(row)
        eligible = [g for g in groups.values() if len(g) >= 8] or [open_rows]
        for group in eligible:
            for row in group[-max(1, round(len(group) * 0.12)):]:
                row["split"] = "val"
    for row in open_rows:
        row["split"] = row["split"] or "train"
    if {r["split"] for r in rows} != {"train", "val"}:
        sys.exit("Both splits need clips. Leave the split column empty to have this done for you.")


def reference(rows, data, chosen):
    """The reference clip gives the model its speaker vector: one clean, medium-length clip."""
    if chosen:
        for row in rows:
            if row["name"].name == Path(chosen).name:
                if row["split"] != "train":
                    sys.exit(f"{chosen} is reserved for validation. Choose a training clip for --ref.")
                return row
        sys.exit(f"--ref {chosen} is not in metadata.csv.")
    return min((r for r in rows if r["split"] == "train"), key=lambda r: abs(r["seconds"] - 10))


def export(data, speaker, ref=None):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", speaker):
        sys.exit("--speaker must be lowercase letters, digits or underscores, starting with a letter.")
    rows = read_rows(data)
    assign_splits(rows)
    ref_row = reference(rows, data, ref)
    out, archive = data / "dataset", data / "voice_dataset.zip"
    with tempfile.TemporaryDirectory(dir=data) as temp:
        stage = Path(temp) / "dataset"
        (stage / "clips").mkdir(parents=True)
        shutil.copyfile(data / ref_row["name"], stage / "ref_clip.wav")
        (stage / "ref_transcript.txt").write_text(ref_row["text"] + "\n", encoding="utf-8")
        shutil.copyfile(DEMO_SCRIPT, stage / "slide_script.txt")
        counts = {}
        for split in ("train", "val"):
            lines = []
            for row in (r for r in rows if r["split"] == split):
                shutil.copyfile(data / row["name"], stage / row["name"])
                lines.append(json.dumps(dict(audio=row["name"].as_posix(), text=row["text"],
                                             ref_audio="ref_clip.wav"), ensure_ascii=False) + "\n")
            (stage / f"{split}_raw.jsonl").write_text("".join(lines), encoding="utf-8")
            counts[split] = len(lines)
        hashes = {p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "audiocodex_manifest.json").write_text(
            json.dumps(dict(speaker=speaker, **counts, files=hashes), indent=2), encoding="utf-8")
        bundle = Path(temp) / "voice_dataset.zip"
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(stage.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(stage))
        if out.exists():
            shutil.rmtree(out)
        stage.rename(out)
        bundle.replace(archive)
    minutes = {s: sum(r["seconds"] for r in rows if r["split"] == s) / 60 for s in counts}
    print(f"Speaker '{speaker}': {counts['train']} training clips ({minutes['train']:.1f} min), "
          f"{counts['val']} validation clips ({minutes['val']:.1f} min)")
    print(f"Reference clip: {ref_row['name']} ({ref_row['seconds']:.1f}s) \"{ref_row['text'][:80]}\"")
    print(f"\nKaggle: upload {archive} as a PRIVATE dataset")
    print("Local:  python training/finetune.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speaker", default="my_voice", help="Name for the voice inside the model (default: %(default)s)")
    parser.add_argument("--ref", help="Clip to use as the voice reference, e.g. clips/talk_0004.wav (default: chosen for you)")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    export(args.data, args.speaker, args.ref)


if __name__ == "__main__":
    main()
