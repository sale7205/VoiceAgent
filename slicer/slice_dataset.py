#!/usr/bin/env python3
"""Step 2: cut transcribed recordings into clean training clips.

Uses the word timestamps in data/aligned/ to drop fillers, stutters, retakes and
low-confidence speech, then merges neighbouring sentences into clips of roughly
3-14 seconds. Writes data/clips/*.wav and data/metadata.csv for you to review.

Recordings already in metadata.csv are left alone, so your corrections survive a
second run. Use --force NAME to cut a recording again from scratch.
"""
import argparse
import csv
import json
import re
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["filename", "duration", "source", "start_sec", "end_sec", "text", "split"]

FILLERS = {"uh", "um", "er", "ah", "hmm", "uhh", "umm"}
HALLUCINATIONS = {"thank you for watching.", "thanks for watching.", "subscribe"}


def norm_words(text: str):
    return re.findall(r"[\w']+", text.lower())


def detect_disfluency(words):
    cleaned = [w["word"].strip().lower().strip(".,?!-\"'") for w in words]
    for i, c in enumerate(cleaned):
        if c in FILLERS:
            return f"filler:{c}"
        if i > 0 and c == cleaned[i - 1] and len(c) >= 1:
            return f"repeat:{c}"
    raw_text = "".join(w["word"] for w in words).strip()
    if "..." in raw_text or raw_text.endswith("-"):
        return "incomplete"
    if raw_text.lower() in HALLUCINATIONS:
        return "hallucination"
    return None


def split_long(words, limit):
    """Break an overlong stretch at its longest pause between two sentences."""
    if words[-1]["end"] - words[0]["start"] <= limit:
        return [words]
    ends = [i for i in range(1, len(words)) if words[i - 1]["word"].strip().endswith((".", "?", "!"))]
    if not ends:
        return [words]
    cut = max(ends, key=lambda i: words[i]["start"] - words[i - 1]["end"])
    return split_long(words[:cut], limit) + split_long(words[cut:], limit)


def extract_clean_clips(aligned: Path, src_name: str, min_dur=2.5, target_max=13.5, hard_max=14.8, pad=0.14):
    wav_path = aligned / f"{src_name}.wav"
    words_path = aligned / f"{src_name}.words.json"
    audio, sr = sf.read(wav_path, dtype="int16")
    assert sr == 24000, f"Expected 24000 Hz, got {sr}"
    total_sec = len(audio) / sr

    data = json.loads(words_path.read_text(encoding="utf-8"))
    all_words = [w for seg in data for w in seg["words"]]

    # 1. Split into sentence/pause units
    units = []
    cur = []
    for idx, w in enumerate(all_words):
        cur.append(w)
        nxt = all_words[idx + 1] if idx + 1 < len(all_words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 9.9
        txt = w["word"].strip()
        if gap >= 0.70 or (txt.endswith((".", "?", "!")) and gap >= 0.25) or nxt is None:
            for part in split_long(cur, target_max):
                units.append({
                    "start": part[0]["start"],
                    "end": part[-1]["end"],
                    "text": "".join(x["word"] for x in part).strip(),
                    "words": part,
                    "avg_p": sum(x["prob"] for x in part) / len(part),
                })
            cur = []

    # 2. Mark bad units (disfluencies, hallucinations, low confidence, retakes)
    keep = [True] * len(units)
    dropped = []
    for i, u in enumerate(units):
        nw_i = norm_words(u["text"])
        reason = None
        if not nw_i:
            reason = "empty"
        else:
            df = detect_disfluency(u["words"])
            if df:
                reason = df
            elif any(w["end"] - w["start"] > 1.6 for w in u["words"]):
                reason = "uncertain_word_boundary"
            elif u["avg_p"] < 0.78:
                reason = f"low_prob:{u['avg_p']:.2f}"
            else:
                for j in range(i + 1, min(len(units), i + 4)):
                    nw_j = norm_words(units[j]["text"])
                    if not nw_j:
                        continue
                    sim = SequenceMatcher(None, nw_i[:6], nw_j[:6]).ratio()
                    full_sim = SequenceMatcher(None, nw_i, nw_j).ratio()
                    if (len(nw_i) >= 3 and sim >= 0.65) or full_sim >= 0.58:
                        reason = f"retake_before_{j}"
                        break
        if reason:
            keep[i] = False
            dropped.append((u["start"], u["end"], reason, u["text"]))

    # 3. Merge adjacent kept units into 5-13.5s clips (never bridging across a dropped unit or long pause > 1.2s)
    merged = []
    i = 0
    while i < len(units):
        if not keep[i]:
            i += 1
            continue
        group = [units[i]]
        j = i + 1
        while j < len(units) and keep[j]:
            gap = units[j]["start"] - group[-1]["end"]
            new_dur = units[j]["end"] - group[0]["start"]
            if gap <= 1.25 and new_dur <= target_max:
                group.append(units[j])
                j += 1
            else:
                break
        start = max(0.0, group[0]["start"] - pad)
        end = min(total_sec, group[-1]["end"] + pad)
        # Avoid bleeding into neighboring unit
        if i > 0:
            start = max(start, (units[i - 1]["end"] + group[0]["start"]) / 2.0)
        if j < len(units):
            end = min(end, (group[-1]["end"] + units[j]["start"]) / 2.0)
        dur = end - start
        text = " ".join(u["text"] for u in group)
        if not text.endswith((".", "?", "!")) or text[:1].islower():
            dropped.append((start, end, "incomplete_phrase", text))
        elif min_dur <= dur <= hard_max:
            merged.append((start, end, dur, text))
        else:
            dropped.append((start, end, f"dur_{dur:.1f}s", text))
        i = j

    return audio, sr, total_sec, merged, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="*", help="Names in data/aligned/ (default: all of them)")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--force", nargs="+", default=[], metavar="NAME",
                        help="Cut these recordings again, discarding your edits to their rows")
    parser.add_argument("--show-dropped", action="store_true", help="Print everything that was left out, and why")
    args = parser.parse_args()

    aligned, clips_dir, meta_path = args.data / "aligned", args.data / "clips", args.data / "metadata.csv"
    available = sorted(p.name.removesuffix(".words.json") for p in aligned.glob("*.words.json"))
    sources = list(dict.fromkeys([*args.sources, *args.force])) or available
    if not sources:
        sys.exit(f"Nothing to slice in {aligned}. Run slicer/transcribe.py first.")
    if unknown := set(sources) - set(available):
        sys.exit(f"Not found in {aligned}: {', '.join(sorted(unknown))}. Available: {', '.join(available)}")

    rows = []
    if meta_path.exists():
        with meta_path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    clips_dir.mkdir(parents=True, exist_ok=True)

    # New filenames keep the current CSV usable until its atomic replacement.
    pending, obsolete = [], []
    with tempfile.TemporaryDirectory(dir=args.data) as temp:
        stage = Path(temp)
        for src in sources:
            replacing = any(r["source"] == src for r in rows)
            if replacing:
                if src not in args.force:
                    print(f"{src}: already in metadata.csv, keeping your reviewed rows")
                    continue
                for old in (r for r in rows if r["source"] == src):
                    old_name = Path(old["filename"])
                    if old_name.parent != Path("clips") or not re.fullmatch(
                            rf"{re.escape(src)}_[0-9]{{4,}}(?:_[0-9]+)?[.]wav", old_name.name):
                        sys.exit(f"Unexpected clip path in metadata.csv: {old_name}")
                    obsolete.append(args.data / old_name)
                rows = [r for r in rows if r["source"] != src]
            audio, sr, raw_sec, clips, dropped = extract_clean_clips(aligned, src)
            if replacing and not clips:
                sys.exit(f"{src}: no usable replacement clips. Keeping existing clips and metadata.")
            for number, (s, e, _, text) in enumerate(clips, start=1):
                chunk = audio[int(s * sr):int(e * sr)]
                name = f"{src}_{number:04d}.wav"
                version = 1
                while (clips_dir / name).exists() or (stage / name).exists():
                    version += 1
                    name = f"{src}_{number:04d}_{version}.wav"
                sf.write(stage / name, chunk, sr, subtype="PCM_16")
                info = sf.info(stage / name)
                if (info.frames, info.channels, info.samplerate, info.subtype) != (len(chunk), 1, 24000, "PCM_16"):
                    raise ValueError(f"Invalid staged clip: {name}")
                pending.append(name)
                rows.append(dict(filename=f"clips/{name}", duration=f"{len(chunk) / sr:.2f}", source=src,
                                 start_sec=f"{s:.2f}", end_sec=f"{e:.2f}", text=text, split=""))
            kept = sum(c[2] for c in clips)
            print(f"{src}: kept {len(clips)} clips, {kept:.0f}s of {raw_sec:.0f}s ({100 * kept / raw_sec:.0f}%), "
                  f"dropped {len(dropped)} segments")
            if args.show_dropped:
                for s, e, reason, text in dropped:
                    print(f"    {s:7.1f}-{e:6.1f}s  {reason:<24} {text[:70]}")

        with (stage / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
            writer.writeheader()
            writer.writerows(rows)

        published = []
        try:
            for name in pending:
                dest = clips_dir / name
                dest.hardlink_to(stage / name)
                published.append(dest)
            (stage / "metadata.csv").replace(meta_path)
        except OSError:
            for dest in published:
                dest.unlink(missing_ok=True)
            raise
    retained = {args.data / r["filename"] for r in rows}
    for path in set(obsolete) - retained:
        path.unlink(missing_ok=True)
    total = sum(float(r["duration"]) for r in rows)
    print(f"\nTotal: {len(rows)} clips, {total / 60:.1f} minutes -> {meta_path}")
    if total < 600:
        print("Aim for at least 10 minutes of clean clips. Record more if you can.")
    print("Next: listen to the clips and fix the text column, then run python slicer/export_dataset.py")


if __name__ == "__main__":
    main()
