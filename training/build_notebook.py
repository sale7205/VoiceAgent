"""Regenerate the self-contained Kaggle notebook from the sibling Python modules."""
import json
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
cells = []


def cell(kind, source):
    body = dict(cell_type=kind, id=f"audio-{len(cells):02d}", metadata={},
                source=dedent(source).strip().splitlines(keepends=True))
    if kind == "code":
        body.update(outputs=[], execution_count=None)
    cells.append(body)


cell("markdown", """
# AudioCodex · Fine-tune Qwen3-TTS on your own voice

Before running: attach your **private** dataset (`voice_dataset.zip` from `slicer/export_dataset.py`),
turn **Internet** on and choose a **GPU T4** accelerator. Keep this notebook private too, because its
outputs contain your voice. Then use **Run All**.

It renders the untouched base model, trains for five epochs, picks the epoch with the lowest
validation loss, and exports a standalone model you can download or use in the last cell.
Stop the session when you are done so it does not use up your weekly GPU quota.
""")
cell("code", '''
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

# To continue an interrupted run, reuse its RUN_NAME and set RESUME_EPOCH to its last finished epoch.
RUN_NAME = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
RESUME_EPOCH = 0
EPOCHS = 5
# Optional: "your-hf-name/my-voice-checkpoints" backs up every epoch to a private Hugging Face repo.
# It needs a Hugging Face write token saved as a Kaggle secret called HF_TOKEN.
PRIVATE_REPO = None
assert re.fullmatch(r"[A-Za-z0-9_-]+", RUN_NAME)
RUN = Path("/kaggle/working/audiocodex") / RUN_NAME
CODE = Path(tempfile.mkdtemp(prefix="audiocodex-code-"))
os.chdir(CODE)
RUN.mkdir(parents=True, exist_ok=True)
matches = list(Path("/kaggle/input").rglob("audiocodex_manifest.json"))
if not matches:
    bundles = []
    for path in Path("/kaggle/input").rglob("voice_dataset.zip"):
        with zipfile.ZipFile(path) as z:
            if "audiocodex_manifest.json" in z.namelist():
                bundles.append(path)
    if len(bundles) == 1:
        unpacked = CODE/"data"
        with zipfile.ZipFile(bundles[0]) as z:
            manifest = json.loads(z.read("audiocodex_manifest.json"))
            for rel in ["audiocodex_manifest.json", *manifest["files"]]:
                path = Path(rel)
                assert not path.is_absolute() and ".." not in path.parts
                target = unpacked/path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(rel))
        matches = [unpacked/"audiocodex_manifest.json"]
assert len(matches) == 1, f"Attach exactly one dataset made by export_dataset.py. Found {matches}."
DATA = matches[0].parent
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
if PRIVATE_REPO and not env.get("HF_TOKEN"):
    from kaggle_secrets import UserSecretsClient
    for label in ("HF_TOKEN", "token"):
        try:
            env["HF_TOKEN"] = UserSecretsClient().get_secret(label)
        except Exception:
            continue
        if env["HF_TOKEN"]:
            break
    assert env.get("HF_TOKEN"), "Add the HF_TOKEN secret under Add-ons > Secrets, or set PRIVATE_REPO = None."
print("Dataset", DATA, "\\nRun", RUN)
subprocess.run(["nvidia-smi"], check=True)
# Retain the image's matching torch/torchaudio builds.
constraints = CODE / "torch-constraints.txt"
constraints.write_text("\\n".join(f"{p}=={version(p)}" for p in ("torch", "torchaudio")))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints),
                "qwen-tts==0.1.1", "transformers==4.57.3", "accelerate==1.12.0",
                "bitsandbytes==0.48.2", "soundfile"], check=True, env=env)
def execute(name, *args):
    subprocess.run([sys.executable, str(CODE/name), *map(str,args)], env=env, check=True)
''')
for path in (HERE / "audiocodex_model.py", HERE / "audiocodex_speech.py", HERE / "audiocodex_train.py",
             HERE / "audiocodex_eval.py", HERE / "test_alignment.py", HERE.parent / "speak.py"):
    # An IPython cell magic makes each module editable in the Kaggle UI.
    cell("code", f"%%writefile {path.name}\n" + path.read_text(encoding="utf-8"))

cell("markdown", "## Check alignment and generate the untouched Base controls")
cell("code", '''
execute("test_alignment.py")
print("Package versions", {p:version(p) for p in ("torch","torchaudio","qwen-tts","transformers","accelerate","bitsandbytes")})
if RESUME_EPOCH and PRIVATE_REPO:
    from huggingface_hub import snapshot_download
    snapshot_download(PRIVATE_REPO, allow_patterns=[f"{RUN.name}/epoch-{i:02d}/*" for i in range(1, RESUME_EPOCH+1)],
                      local_dir=str(RUN.parent), token=env["HF_TOKEN"])
execute("audiocodex_eval.py","--data",DATA,"--run",RUN)
''')
cell("markdown", "## Train from Base and save each epoch")
cell("code", '''
hub_args = ["--repo", PRIVATE_REPO] if PRIVATE_REPO else []
execute("audiocodex_train.py","--data",DATA,"--run",RUN,"--resume",RESUME_EPOCH,"--epochs",EPOCHS,*hub_args)
''')
cell("markdown", "## Compare the epoch probes and choose a checkpoint")
cell("code", '''
from IPython.display import Audio, display
metrics = [json.loads(p.read_text()) for p in sorted(RUN.glob("epoch-*/metrics.json"))]
assert len(metrics) == EPOCHS, metrics
for m in metrics:
    print(m)
for p in sorted(RUN.glob("epoch-*/probe-*.wav")):
    print(p.parent.name, p.stem)
    display(Audio(filename=str(p), normalize=False))
''')
cell("code", '''
EPOCH_OVERRIDE = None  # Set to an epoch number after listening, then rerun from this cell down.
winner = EPOCH_OVERRIDE or min(metrics, key=lambda m: (m["val_total"],m["epoch"]))["epoch"]
assert 1 <= winner <= EPOCHS
(RUN/"selection.json").write_text(json.dumps({"epoch": winner,
    "criterion": "listening override" if EPOCH_OVERRIDE else "validation loss"}, indent=2))
execute("audiocodex_eval.py","--data",DATA,"--run",RUN,"--epoch",winner,"--keep-custom")
''')
cell("code", '''
import random
def blind_test(paths, directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = list(paths)
    random.SystemRandom().shuffle(paths)
    key = {}
    for i,p in enumerate(paths):
        name = f"sample-{i+1:02d}.wav"
        shutil.copyfile(p, directory/name)
        key[name] = str(p.relative_to(RUN))
        print(name)
        display(Audio(filename=str(directory/name), normalize=False))
    (directory/"answer-key.json").write_text(json.dumps(key, indent=2))
for task in ("slide","business","unseen-symbols","unseen-spoken"):
    base = RUN/"audio/base/seed-42"
    ft = RUN/f"audio/epoch-{winner:02d}/seed-42"
    print(task)
    blind_test([base/f"{task}-icl.wav", ft/f"{task}-icl.wav", ft/f"{task}-custom.wav"],
               RUN/"blind"/f"epoch-{winner:02d}"/task)
''')
cell("markdown", """
## Speak with your new voice

Change the text and rerun this cell as often as you like.
""")
cell("code", '''
TEXT = """
Hello, this is my new voice. I only had to train it once, and now it can read anything I type.
"""
(CODE/"text.txt").write_text(TEXT, encoding="utf-8")
MODEL = RUN/f"custom-epoch-{winner:02d}"
execute("speak.py","--model",MODEL,"--file",CODE/"text.txt","--out",RUN/"speech.wav")
display(Audio(filename=str(RUN/"speech.wav"), normalize=False))
''')
cell("markdown", """
## Download the model to use it on your own computer

This packs the model into one file, `my_voice_model.zip`, in the Output panel. Unzip it inside the
`models/` folder of the repo, then run `python speak.py --text "Hello"`.
""")
cell("code", '''
speaker = json.loads((DATA/"audiocodex_manifest.json").read_text())["speaker"]
assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", speaker), "Invalid speaker name"
bundle = Path("/kaggle/working/my_voice_model.zip")
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as z:
    for path in sorted(MODEL.rglob("*")):
        if path.is_file():
            z.write(path, Path(speaker)/path.relative_to(MODEL))
print(bundle, f"{bundle.stat().st_size/1e9:.1f} GB. Download it, then stop the session.")
''')
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
    "kernelspec": {"name":"python3","language":"python","display_name":"Python 3"},
    "language_info": {"name":"python"}})
(HERE/"kaggle_finetune.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
