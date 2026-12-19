"""Offline regression checks using temporary, synthetic data."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slicer"))
sys.path.insert(0, str(ROOT / "training"))
import export_dataset
import finetune
import slice_dataset


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        aligned = self.data / "aligned"
        aligned.mkdir()
        self.words = aligned / "sample.words.json"
        self.meta = self.data / "metadata.csv"
        sf.write(aligned / "sample.wav", np.zeros(24000 * 12), 24000)
        sentences = ["This one is easy.", "Our job was done."]
        self.words.write_text(json.dumps([
            {"words": [dict(start=6*i+j, end=6*i+j+0.9, word=" "+word, prob=1)
                       for j, word in enumerate(sentence.split())]}
            for i, sentence in enumerate(sentences)
        ]))
        self.cut()
        self.meta.write_text(self.meta.read_text().replace("easy", "reviewed"))

    def cut(self, *args):
        with patch.object(sys, "argv", ["slice_dataset.py", "--data", str(self.data), *args]):
            slice_dataset.main()

    def snapshot(self):
        return {p.name: p.read_bytes() for p in [self.meta, *self.data.glob("clips/*.wav")]}

    def test_failed_replacement_preserves_review(self):
        before = self.snapshot()
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.cut("--force", "sample")
        self.assertEqual(before, self.snapshot())
        for content, error in [("{", json.JSONDecodeError), ("[]", SystemExit)]:
            self.words.write_text(content)
            with self.assertRaises(error):
                self.cut("--force", "sample")
            self.assertEqual(before, self.snapshot())

    def test_review_and_replacement(self):
        self.cut()
        self.assertIn("reviewed", self.meta.read_text())
        self.cut("--force", "sample")
        self.assertNotIn("reviewed", self.meta.read_text())
        with self.meta.open() as f:
            paths = {self.data / row["filename"] for row in csv.DictReader(f)}
        self.assertEqual(paths, set(self.data.glob("clips/*.wav")))
        self.assertEqual(len(paths), 2)

    def test_reference_and_archive(self):
        with self.assertRaisesRegex(SystemExit, "validation"):
            export_dataset.export(self.data, "demo", "clips/sample_0002.wav")
        export_dataset.export(self.data, "demo", "clips/sample_0001.wav")
        with zipfile.ZipFile(self.data / "voice_dataset.zip") as archive:
            manifest = json.loads(archive.read("audiocodex_manifest.json"))
            self.assertEqual((manifest["train"], manifest["val"]), (1, 1))
            self.assertIn(b"reviewed", archive.read("ref_transcript.txt"))
            for path in manifest["files"]:
                self.assertEqual(archive.read(path), (self.data / "dataset" / path).read_bytes())

    def test_repeated_exports_are_independent(self):
        run = self.data / "runs" / "demo"
        with patch.object(finetune, "ROOT", self.data):
            for i in range(4):
                source = run / "custom-epoch-03"
                source.mkdir(parents=True)
                (source / "config.json").write_text(str(i))
                dest = finetune.publish_model(run, 3, "demo")
                self.assertEqual(dest.parent, self.data / "models")
                self.assertEqual((dest / "config.json").read_text(), str(i))
        self.assertEqual(len(list(self.data.glob("models/*/config.json"))), 4)


if __name__ == "__main__":
    unittest.main()
