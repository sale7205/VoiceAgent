![VoiceAgent — Qwen3-TTS LoRA fine-tuning](docs/voiceagent.svg)

[![CPU checks](https://github.com/sale7205/VoiceAgent/actions/workflows/tests.yml/badge.svg)](https://github.com/sale7205/VoiceAgent/actions/workflows/tests.yml)
[![Base model](https://img.shields.io/badge/Qwen3--TTS-1.7B-716abf)](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
[![MIT code](https://img.shields.io/badge/code-MIT-29608a)](LICENSE)

**Train a voice once, then generate speech locally from text alone.** VoiceAgent turns English recordings into a reviewed dataset, fine-tunes Qwen3-TTS with LoRA and exports a standalone voice model. After export, the speaker vector lives in the checkpoint, so you can put the reference WAV away.

[Setup](#set-up) · [Kaggle notebook](training/kaggle_finetune.ipynb) · [Local training](#option-b-your-own-nvidia-gpu) · [Inference](#6-text-to-speech) · [Model details](#how-it-works)

## What you get

| Stage | Where it runs | Output |
| --- | --- | --- |
| Transcribe and slice with Whisper | Your computer | Short WAV clips and an editable CSV |
| Review and export | Your computer | Training and validation splits plus a reference clip |
| Fine-tune the talker | Local NVIDIA GPU or Kaggle | A merged model with a named speaker |
| Generate speech | Your computer | WAV audio from a sentence, file or interactive prompt |

After training, this is the entire inference command for a single installed voice.

```bash
python speak.py --text "The train leaves at six. Can you meet me at the station?"
```

**Model access.** The training scripts download [Qwen’s public 1.7B base weights](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base). This repository contains the training and inference code. You supply your own recordings and keep your personal model private.

> **Only clone your own voice, or one whose owner has clearly agreed.** Tell listeners when speech is generated.

## What you need

- Python 3.10 to 3.12 and [ffmpeg](https://ffmpeg.org/download.html) (`brew install ffmpeg`, or `sudo apt install ffmpeg`)
- 15 to 20 minutes of your voice. Aim for at least 10 minutes left after slicing

| Task | Hardware and setup |
|---|---|
| Prepare recordings | CPU or GPU. A Mac works for this step. |
| Train locally | NVIDIA GPU on Linux or Windows with WSL2. The default configuration targets a 16 GB T4. |
| Train on Kaggle | A GPU session with internet access. Account verification may be required. Free GPU availability and quotas vary. |
| Generate speech | NVIDIA GPU recommended. Apple Silicon and CPU are less tested and use full precision. Allow about 7 GB for 1.7B parameters alone, plus memory for the tokenizer, runtime and audio. |

Allow several GB of disk space each for the base model and exported voice. The first transcription and training runs download model files.

## Set up

Use a compatible Python version and install FFmpeg first.

```bash
git clone https://github.com/sale7205/VoiceAgent.git
cd VoiceAgent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Record your voice

Put your recordings in [`recordings/`](recordings/). Phone recordings work well, and `.m4a`, `.wav`, `.mp3` and `.flac` are all accepted.

Need something to read? [`recording_scripts/`](recording_scripts/) has seven scripts of about 6 minutes each. Start with the `easy_` ones.

- Use the same microphone, room and distance every time. The model learns the room as well as the voice.
- Turn off noise reduction and voice enhancement. Record in a lossless format if you can.
- Pause for about a second between paragraphs. The slicer cuts at pauses.
- If you slip, pause and read the whole sentence again. The slicer usually drops the failed take.
- Speak the way you want the model to speak.

## 2. Transcribe and slice

```bash
python slicer/transcribe.py
python slicer/slice_dataset.py
```

The first command converts the audio and uses Whisper to time every word. The second cuts clips of about 3 to 14 seconds and leaves out fillers, stutters, repeated takes and unclear speech. Add `--show-dropped` to see what was left out and why.

For technical vocabulary, try `python slicer/transcribe.py --model medium.en` on the first run. It is slower and may improve accuracy.

To replace existing transcripts, run `python slicer/transcribe.py --model medium.en --force`. This updates the word timestamps. To apply them to previously sliced recordings, run `python slicer/slice_dataset.py --force NAME` for each one. Use the source name printed by the slicer, such as `reading` for `reading.words.json`. **Back up your reviewed data first.** Successful re-slicing replaces that recording’s edits and can change clip filenames. Review the new rows and export again.

## 3. Review the text

**This step matters most.** The model learns to say exactly what the text claims you said, so wrong text teaches wrong pronunciation.

Open `data/metadata.csv` in a spreadsheet (see the [fictional example](examples/metadata.example.csv)), listen to the clips in `data/clips/`, and then:

- Fix the `text` column wherever it differs from what you hear, especially names, acronyms and numbers.
- Delete the row of any clip with noise, a cut-off word or a bad take.
- Leave `split` empty. The next step holds back some clips to check the training.

In a spreadsheet, type `She said, "Wait here."` directly into one `text` cell.
If you edit the CSV in a text editor, wrap the whole transcript in double quotes
and double each quote inside it. The same cell becomes `"She said, ""Wait here."""`.
This keeps the comma inside the transcript and the next column in place.

You can add recordings later and run step 2 again. Rows you have already reviewed are kept.

## 4. Export the dataset

```bash
python slicer/export_dataset.py --speaker my_voice
```

This creates `data/voice_dataset.zip` for Kaggle and `data/dataset/` for local training. It also picks a clip of about 10 seconds as the voice reference. To choose a better one yourself, add `--ref clips/NAME.wav`. Choose a clip from the training split. The exporter rejects validation clips as references.

## 5. Fine-tune, once

### Option A: Kaggle

1. On [Kaggle](https://www.kaggle.com/datasets), create a **new dataset** and upload `data/voice_dataset.zip`. Keep it **private**.
2. Create a **new notebook**, choose **File → Import Notebook** and select [`training/kaggle_finetune.ipynb`](training/kaggle_finetune.ipynb). Keep it private too.
3. In the notebook's side panel, add your dataset as an input, set the accelerator to **GPU T4** and turn **Internet** on.
4. Choose **Run All**. The notebook prepares the base model, trains adapters and packages the selected checkpoint.
5. Listen to the samples. You can type your own text in the "Speak with your new voice" cell.
6. Download `my_voice_model.zip` from the Output panel. It is several GB. Then **stop the session** to save your weekly GPU quota.
7. Unzip it inside a folder called `models/` in this repo, so that you have `models/my_voice/config.json`.

Kaggle sessions can be interrupted. To back up every epoch, set `PRIVATE_REPO` in the notebook's first code cell to a private Hugging Face repo name and add your write token as a Kaggle secret called `HF_TOKEN`.

### Option B: your own NVIDIA GPU

```bash
pip install -r requirements-train.txt
python training/finetune.py
```

This downloads the base model the first time, trains for five epochs, keeps the epoch with the lowest validation loss and saves the voice to `models/my_voice/`. Listening samples are in `runs/`.

| To do this | Run |
|---|---|
| Continue after an interruption | `python training/finetune.py --run RUN_NAME --resume LAST_FINISHED_EPOCH` |
| Export a different epoch | `python training/finetune.py --run RUN_NAME --use-epoch 3` |
| Hear the untouched base model too | add `--compare-base` |

Use the run directory printed at startup to find `RUN_NAME`. Keep the original exported dataset for resuming and re-exporting. If the voice folder already exists, the local exporter appends the run name and epoch, then a number as needed. It prints the exact path to use with `--model`.

### Keep multiple voices separate

Use a separate recording and data folder for each speaker. For example, install `requirements-train.txt` for local training, put the second speaker’s audio in `recordings/second/` and run these commands from the project root.

```bash
python slicer/transcribe.py --recordings recordings/second --data data/second
python slicer/slice_dataset.py --data data/second
# Review data/second/metadata.csv before continuing.
python slicer/export_dataset.py --data data/second --speaker second
python training/finetune.py --data data/second/dataset
python speak.py --model models/second --text "Hello from the second voice."
```

For Kaggle, upload `data/second/voice_dataset.zip` instead of running local training. The notebook archive will contain a folder called `second/`. When several models are installed, select one with `--model models/NAME`.

## 6. Text to speech

You don't need to train again. Install the speech packages if you haven't yet:

```bash
pip install -r requirements-train.txt
```

Generate a short line or read the included demo script aloud. The first command writes `speech.wav` and the second writes `talk.wav`. Existing output files with those names will be replaced.

```bash
python speak.py --text "Hello, this is my own voice."
```

```bash
python speak.py --file examples/demo_script.txt --out talk.wav
```

Run `python speak.py` with no text to keep the model loaded and type one line after another. Each line becomes its own WAV file.

- The default seed is 42. Change it with `--seed 7` for another take. Results can vary across devices.
- Long text is split into sentences, which keeps the voice from drifting.
- If an acronym or number comes out wrong, write it the way it sounds, such as "twelve point five milliseconds".
- An NVIDIA GPU is the fast option. Apple Silicon and CPU are supported but slower and less tested. If a Mac gives an error, try `--device cpu`.

## If something goes wrong

| Problem | What to do |
|---|---|
| Very few clips survive slicing | Run `python slicer/slice_dataset.py --force NAME --show-dropped`. This discards your edits for that recording. Usually the fix is longer pauses and a quieter room |
| It doesn't sound enough like you | Add more clean minutes from the same setup, and check the text in step 3 again |
| It mispronounces words | Look for transcript mistakes first, then record sentences that use those words |
| "Attach exactly one dataset" on Kaggle | Attach only the dataset made from `voice_dataset.zip` |
| PyTorch cannot see a GPU | Run `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"` in the active environment. On Linux or WSL2, check `nvidia-smi` and install the training requirements in a fresh environment. |
| Package conflicts | Check `python -m pip check` and confirm that you are using the project virtual environment and a supported Python version. |
| SoX warning | The CPU alignment test can pass without SoX. To remove the warning, run `brew install sox` or `sudo apt install sox`. |
| Out of GPU memory | Close other programs using the GPU, or use the Kaggle option |

## How it works

The [adapter code](training/audiocodex_model.py) attaches rank-16 LoRA layers to the talker’s self-attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). The base parameters stay frozen. Training uses mixed precision.

The [export step](training/audiocodex_eval.py) merges the adapters, saves the speaker vector and reloads the named voice. This trades a larger standalone checkpoint for a simpler inference command. Keep the checkpoint private even if you delete the source audio.

By default the exporter holds out the final 12% of rows (rounded, at least one clip) of each recording with at least eight clips. If all recordings are shorter, it takes the last rows across the dataset. Keep the CSV in recording order. Validation loss measures how well the model predicts held-out speech. Listen to the samples before choosing the voice you prefer.

| Path | Purpose |
|---|---|
| [`slicer/`](slicer/) | Transcribe, slice and export |
| [`training/`](training/) | Model code, local training and the Kaggle notebook |
| [`speak.py`](speak.py) | Text to speech |
| [`examples/demo_script.txt`](examples/demo_script.txt) | Text used for listening samples |

If you change the code in `training/` or `speak.py`, run `python training/build_notebook.py` to update the notebook. With `requirements-train.txt` installed, `python training/test_alignment.py` checks the training math on CPU without downloading the model. See [Contributing](CONTRIBUTING.md) for the full test commands.

The scripts are built for English and have only been tested in English.

## Your privacy

Git ignores the default recording, data, run and model directories. Check `git status` before committing, especially if you use custom paths. Kaggle receives the clips and transcripts you upload. Optional Hugging Face backups include checkpoints and generated voice samples. Anyone who has your trained model can make it say anything, so treat the model as carefully as the recordings.

## License

The code is under the [MIT License](LICENSE). Qwen3-TTS is made by the Qwen team and has its own license, shown on its model page.
