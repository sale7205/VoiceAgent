"""Single-GPU training. finetune.py and the Kaggle notebook run this in a clean subprocess."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import tempfile
import zipfile

import soundfile as sf
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import save_file
from transformers import get_cosine_schedule_with_warmup

from audiocodex_model import BASE_ID, BASE_REV, attach, verify_prefix, losses, restore_adapter
from audiocodex_speech import load_model

ACCUM = 4
SEED = 42


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_data(root, scratch):
    """Verify the exporter manifest, including WAVs repackaged in a Kaggle clips.zip."""
    manifest = json.loads((root / "audiocodex_manifest.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", manifest["speaker"]):
        raise ValueError("Invalid speaker name in dataset manifest.")
    paths = {}
    for rel, expected in manifest["files"].items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Invalid dataset path {rel}")
        path = root / rel
        if not path.exists() and rel.startswith("clips/") and (root / "clips.zip").exists():
            path = scratch / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(root / "clips.zip") as archive:
                member = rel if rel in archive.namelist() else Path(rel).name
                path.write_bytes(archive.read(member))
        if digest(path) != expected:
            raise ValueError(f"Dataset checksum mismatch: {rel}")
        paths[rel] = path
    splits = {}
    seen = set()
    for name in ("train", "val"):
        rows = [json.loads(line) for line in paths[f"{name}_raw.jsonl"].read_text(encoding="utf-8").splitlines()]
        assert len(rows) == manifest[name] and rows
        for row in rows:
            rel = row["audio"]
            assert rel in paths and rel not in seen and row["ref_audio"] == "ref_clip.wav"
            assert row["text"].strip()
            seen.add(rel)
        splits[name] = rows
    return paths, splits


def base_path():
    return Path(snapshot_download(BASE_ID, revision=BASE_REV))


@torch.no_grad()
def encode_examples(tts, paths, splits):
    # The bundled tokenizer is pinned by the Base snapshot. Encode one WAV at a time on T4.
    examples = {}
    for split, rows in splits.items():
        examples[split] = []
        for row in rows:
            wave, sr = sf.read(paths[row["audio"]], dtype="float32")
            assert sr == 24000 and wave.ndim == 1
            code = tts.model.speech_tokenizer.encode(wave, sr=sr).audio_codes[0].detach().cpu().long()
            assert code.ndim == 2 and code.shape[1] == 16 and len(code) > 0
            assert 0 <= code.min() and code.max() < tts.model.talker.code_predictor.config.vocab_size
            ids = tts._tokenize_texts([tts._build_assistant_text(row["text"])])[0].cpu()
            examples[split].append((ids, code))
        print(f"Encoded {len(rows)} {split} clips", flush=True)
    return examples


def speaker_vector(tts, ref):
    audio, sr = sf.read(ref, dtype="float32")
    assert sr == 24000
    with torch.no_grad():
        # clone outside inference_mode so autograd can safely save inputs derived from it.
        return tts.model.extract_speaker_embedding(audio, sr).detach().clone()


def train(args):
    import bitsandbytes as bnb
    from audiocodex_eval import probe

    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    acc = Accelerator(mixed_precision="fp16")
    if acc.num_processes != 1 or acc.device.type != "cuda":
        raise RuntimeError("Training needs one NVIDIA GPU.")
    repo = args.repo
    hub = HfApi() if repo else None
    if hub:
        hub.create_repo(repo, private=True, exist_ok=True)
        if not hub.model_info(repo).private:
            raise RuntimeError("Checkpoint destination must be private.")
    with tempfile.TemporaryDirectory() as scratch:
        paths, splits = verify_data(args.data, Path(scratch))
        tts = load_model(base_path())
        model = tts.model.eval()
        params = attach(model)
        speaker = speaker_vector(tts, paths["ref_clip.wav"])
        examples = encode_examples(tts, paths, splits)
        verify_prefix(model, examples["train"][0][0].to(acc.device), speaker)
    print("Adapters:", len(params)//2, "layers,", sum(p.numel() for p in params.values()), "parameters")
    (run / "trainable_names.txt").write_text("\n".join(params))
    model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = bnb.optim.AdamW8bit(list(params.values()), lr=1e-5, weight_decay=0.01)
    count = len(examples["train"])
    total = args.epochs * math.ceil(count / ACCUM)
    scheduler = get_cosine_schedule_with_warmup(opt, num_warmup_steps=min(8, total), num_training_steps=total)
    opt = acc.prepare_optimizer(opt)
    signature = {"base": BASE_REV, "dataset": digest(args.data / "audiocodex_manifest.json"),
                 "trainer": digest(__file__), "model_code": digest(Path(__file__).with_name("audiocodex_model.py")),
                 "scheduled_updates": total}
    start, updates = 1, 0
    if args.resume:
        ep = f"epoch-{args.resume:02d}"
        directory = run / ep
        if not directory.exists() and hub:
            directory.mkdir()
            for filename in ("adapters.safetensors", "state.pt", "metrics.json"):
                download = hf_hub_download(repo, f"{run.name}/{ep}/{filename}")
                shutil.copyfile(download, directory / filename)
        state = torch.load(directory / "state.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["epoch"] != args.resume:
            raise ValueError("This checkpoint came from a different dataset, code version or --epochs setting.")
        restore_adapter(params, directory / "adapters.safetensors")
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        acc.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, updates = args.resume + 1, state["updates"]
    for epoch in range(start, args.epochs + 1):
        directory = run / f"epoch-{epoch:02d}"
        if directory.exists():
            raise FileExistsError(f"Existing epoch in {directory}. Choose a fresh run or resume its last epoch.")
        model.talker.train()
        model.talker.code_predictor.eval()
        order = list(range(count))
        random.Random(SEED + epoch).shuffle(order)
        sums = torch.zeros(2, device=acc.device)
        skips = 0
        for offset in range(0, count, ACCUM):
            group = order[offset:offset + ACCUM]
            opt.zero_grad(set_to_none=True)
            for i in group:
                ids, codes = (x.to(acc.device) for x in examples["train"][i])
                with acc.autocast():
                    first, residual = losses(model, ids, codes, speaker)
                    loss = (first + 0.3 * residual) / len(group)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss in example {i}")
                sums += torch.stack((first.detach(), residual.detach()))
                acc.backward(loss)
            norm = acc.clip_grad_norm_(list(params.values()), 1.0)
            if updates == 0 and torch.isfinite(norm):
                assert any(torch.count_nonzero(p.grad) for k, p in params.items()
                           if k.endswith("lora_B") and p.grad is not None), "No adapter gradient"
            opt.step()
            if opt.step_was_skipped:
                skips += 1
            else:
                scheduler.step()
                updates += 1
            print(f"epoch={epoch} updates={updates}/{total} grad_norm={norm.item():.3g} "
                  f"LR={scheduler.get_last_lr()[0]:.2g} skips={skips}", flush=True)
        if skips == math.ceil(count / ACCUM):
            raise FloatingPointError("All optimizer steps were skipped")
        model.eval()
        with torch.no_grad(), acc.autocast():
            values = [torch.stack(losses(model, ids.to(acc.device), codes.to(acc.device), speaker))
                      for ids, codes in examples["val"]]
        val_first, val_res = torch.stack(values).mean(0).tolist()
        if not math.isfinite(val_first + val_res):
            raise FloatingPointError("Nonfinite validation loss")
        metrics = dict(epoch=epoch, successful_updates=updates, skipped=skips,
                       train_first=float(sums[0]/count), train_residual=float(sums[1]/count),
                       val_first=val_first, val_residual=val_res, val_total=val_first + 0.3*val_res)
        with tempfile.TemporaryDirectory(dir=run) as temp:
            stage = Path(temp) / directory.name
            stage.mkdir()
            save_file({k: v.detach().cpu() for k, v in params.items()}, str(stage / "adapters.safetensors"))
            torch.save(dict(epoch=epoch, updates=updates, signature=signature, optimizer=opt.state_dict(),
                            scheduler=scheduler.state_dict(), scaler=acc.scaler.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), stage / "state.pt")
            (stage / "metrics.json").write_text(json.dumps(metrics, indent=2))
            stage.rename(directory)
        print(metrics, flush=True)
        if hub:
            hub.upload_folder(repo_id=repo, folder_path=directory, path_in_repo=f"{run.name}/{directory.name}")
        if epoch in (1, (args.epochs + 1) // 2, args.epochs):
            with torch.random.fork_rng(devices=[0]):
                probe(tts, args.data, directory)
            if hub:
                hub.upload_folder(repo_id=repo, folder_path=directory, path_in_repo=f"{run.name}/{directory.name}",
                                  allow_patterns=["probe-*.wav"])
    print("Epoch checkpoints:", run, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--repo")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    train(p.parse_args())
