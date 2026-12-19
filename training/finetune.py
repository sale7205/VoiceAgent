#!/usr/bin/env python3
"""Step 5 (local): fine-tune on your own NVIDIA GPU and save the finished voice to models/.

Runs the checks, trains, picks the epoch with the lowest validation loss, renders
listening samples and exports a standalone model for speak.py.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def execute(script, *args):
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    result = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], env=env)
    if result.returncode:
        sys.exit(f"{script} failed. See the error above.")


def publish_model(run, epoch, speaker):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", speaker):
        sys.exit("Invalid speaker in dataset manifest.")
    source = run / f"custom-epoch-{epoch:02d}"
    if not (source / "config.json").is_file():
        sys.exit(f"No exported model in {source}.")
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    dest = models / speaker
    stem = f"{speaker}-{run.name}-epoch{epoch}"
    version = 1
    while dest.exists() or dest.is_symlink():
        dest = models / (stem if version == 1 else f"{stem}-{version}")
        version += 1
    return source.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset")
    parser.add_argument("--run", help="Run name. Reuse it with --resume after an interruption")
    parser.add_argument("--resume", type=int, default=0, metavar="EPOCH", help="Last finished epoch to continue from")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--use-epoch", type=int, metavar="EPOCH",
                        help="With --run: skip training and export this epoch instead of the automatic choice")
    parser.add_argument("--compare-base", action="store_true", help="Also render the samples with the untouched base model")
    args = parser.parse_args()

    if args.epochs < 1 or args.resume < 0 or (args.use_epoch is not None and args.use_epoch < 1):
        parser.error("Epoch numbers start at 1. Use --resume 0 for a new run.")
    if args.resume and args.use_epoch:
        parser.error("Choose either --resume or --use-epoch.")
    if not (args.data / "audiocodex_manifest.json").exists():
        sys.exit(f"No dataset in {args.data}. Run slicer/export_dataset.py first.")
    if (args.resume or args.use_epoch) and not args.run:
        sys.exit("--resume and --use-epoch need --run NAME (a folder in runs/).")
    if args.run and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        sys.exit("--run may only contain letters, digits, hyphens and underscores.")
    import torch
    if not torch.cuda.is_available():
        sys.exit("Training needs an NVIDIA GPU, and PyTorch cannot see one here. "
                 "Use the free Kaggle notebook instead: training/kaggle_finetune.ipynb")

    run = ROOT / "runs" / (args.run or datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    print(f"Run directory: {run}", flush=True)
    if args.use_epoch and not (run / f"epoch-{args.use_epoch:02d}" / "metrics.json").is_file():
        sys.exit(f"No finished epoch {args.use_epoch} in {run}.")
    if not args.use_epoch:
        execute("test_alignment.py")
        execute("audiocodex_train.py", "--data", args.data, "--run", run, "--epochs", args.epochs, "--resume", args.resume)
    if args.compare_base:
        execute("audiocodex_eval.py", "--data", args.data, "--run", run)
    metrics = [json.loads(p.read_text()) for p in sorted(run.glob("epoch-*/metrics.json"))]
    if not metrics:
        sys.exit(f"No finished epochs in {run}.")
    best = args.use_epoch or min(metrics, key=lambda m: (m["val_total"], m["epoch"]))["epoch"]
    execute("audiocodex_eval.py", "--data", args.data, "--run", run, "--epoch", best, "--keep-custom")

    speaker = json.loads((args.data / "audiocodex_manifest.json").read_text(encoding="utf-8"))["speaker"]
    final = publish_model(run, best, speaker)
    print(f"\nEpoch {best} exported to {final}")
    print(f"Listening samples: {run / 'audio'}")
    print(f'Try it: python speak.py --model {shlex.quote(str(final))} --text "Hello, this is my new voice."')


if __name__ == "__main__":
    main()
