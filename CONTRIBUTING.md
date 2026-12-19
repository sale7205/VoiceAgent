# Contributing to AudioCodex

For a bug report, include your operating system, Python version, GPU, command and the smallest relevant error message. Remove personal paths, transcripts, tokens and private repository names. Use synthetic inputs for examples.

## Local checks

Use Python 3.10–3.12 in a virtual environment with FFmpeg installed. SoX suppresses a warning from the speech library.

```bash
python -m pip install -r requirements.txt -r requirements-train.txt
python -m pip check
python -m unittest discover -s tests -v
python training/test_alignment.py
python training/build_notebook.py
git status --short
```

The tests run on CPU without downloading model weights. The workflow tests create temporary WAVs and check review preservation, failed writes, dataset splits, archive contents and repeat exports. The alignment test uses a tiny Qwen model initialized locally.

Edit the Python sources and regenerate the notebook before submitting changes. Include the generated notebook if it changed. Keep all notebook outputs empty. Mention which training or synthesis paths you tested and what hardware you used.

## Before sharing

Review the staged diff and file list. Keep recordings, transcripts, datasets, models, credentials and generated speech private. Only use voices for which you have permission. Public issue attachments and notebook outputs can expose audio even when Git ignores local WAV files.
