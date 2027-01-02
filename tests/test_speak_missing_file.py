"""CPU-only CLI checks for missing --file paths in speak.py."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import speak


class SpeakMissingFileTests(unittest.TestCase):
    def test_missing_file_exits_cleanly_before_model_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_script.txt"
            with patch.object(speak, "find_model") as find_mock, patch.object(
                sys, "argv", ["speak.py", "--file", str(missing)]
            ):
                with self.assertRaises(SystemExit) as ctx:
                    speak.main()
                find_mock.assert_not_called()
            msg = str(ctx.exception)
            self.assertIn("missing_script.txt", msg)
            self.assertIn("--file", msg)

    def test_inline_text_and_valid_file_still_render_without_real_weights(self):
        fake_mod = types.ModuleType("audiocodex_speech")
        fake_mod.chunks = lambda line: [line] if line.strip() else []
        fake_mod.load_model = MagicMock(return_value="stub-tts")
        fake_mod.render = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "demo_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            script = tmp_dir / "lines.txt"
            script.write_text("Synthetic line one.\n", encoding="utf-8")
            out_wav = tmp_dir / "out.wav"

            with patch.dict(sys.modules, {"audiocodex_speech": fake_mod}):
                with patch.object(
                    sys,
                    "argv",
                    ["speak.py", "--model", str(model_dir), "--text", "Inline check.", "--out", str(out_wav)],
                ):
                    speak.main()
                with patch.object(
                    sys,
                    "argv",
                    ["speak.py", "--model", str(model_dir), "--file", str(script), "--out", str(out_wav)],
                ):
                    speak.main()

            self.assertEqual(fake_mod.render.call_count, 2)
            self.assertEqual(fake_mod.render.call_args_list[0].args[1], ["Inline check."])
            self.assertEqual(fake_mod.render.call_args_list[1].args[1], ["Synthetic line one."])


if __name__ == "__main__":
    unittest.main()
