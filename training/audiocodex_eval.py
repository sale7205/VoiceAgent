"""Matched Qwen synthesis, epoch probes and custom checkpoint reload verification."""
import argparse
import gc
import json
from pathlib import Path
import tempfile

import soundfile as sf
import torch
from safetensors import safe_open
from audiocodex_model import SPEAKER_ID, attach, export_custom, forward_logits, restore_adapter
from audiocodex_speech import chunks, load_model, render
from audiocodex_train import base_path, digest, speaker_vector

PROBES = [
    "At Mach 0.85, the CFD estimate and the FEA result agreed within 2.4 percent.",
    "Our finance team approved the smaller rollout after the second supplier met its delivery target.",
]
BUSINESS = [
    "Good afternoon. Today I want to explain why we changed the rollout schedule, and what that decision means for our customers.",
    "During our busiest hour, the service answered most requests quickly. The slowest requests told a different story.",
    "We traced the delay to two suppliers sending updates at the same time. Both jobs were competing for one database connection.",
    "We staggered the jobs and repeated the test with live traffic. The queue cleared before the next reporting window.",
    "That gave finance a simpler choice. We could expand capacity immediately, or fund a smaller change and measure its effect first.",
    "We chose the smaller change. Next month we will review the latency figures, the invoice, and the feedback from our support team.",
]


def prompt(tts, data, xvector=False):
    return tts.create_voice_clone_prompt(ref_audio=str(data/"ref_clip.wav"),
        ref_text=(data/"ref_transcript.txt").read_text(encoding="utf-8").strip(), x_vector_only_mode=xvector)


def probe(tts, data, epoch_dir):
    for name, xonly in (("icl", False), ("speaker-vector", True)):
        render(tts, PROBES, epoch_dir / f"probe-{name}.wav", 42, prompt(tts, data, xonly))


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def check_logits(reference, actual):
    for before, after in zip(reference, actual, strict=True):
        before, after = before.float().cpu(), after.float().cpu()
        relative_rms = (after-before).square().mean().sqrt() / before.square().mean().sqrt().clamp_min(1e-6)
        if not torch.isfinite(relative_rms) or relative_rms.item() > 0.01:
            raise ValueError(f"Reloaded logits failed merge check: relative RMS error {relative_rms.item():.4g}")


@torch.no_grad()
def evaluate(args):
    from audiocodex_train import verify_data
    with tempfile.TemporaryDirectory() as scratch:
        paths, splits = verify_data(args.data, Path(scratch))
        validation = splits["val"][0]
        wave, sr = sf.read(paths[validation["audio"]], dtype="float32")
    name = json.loads((args.data/"audiocodex_manifest.json").read_text(encoding="utf-8"))["speaker"]
    if args.epoch:
        epoch_dir = args.run / f"epoch-{args.epoch:02d}"
        state = torch.load(epoch_dir / "state.pt", map_location="cpu", weights_only=True)
        if state["signature"]["dataset"] != digest(args.data / "audiocodex_manifest.json"):
            raise ValueError("This epoch belongs to a different dataset. Restore the original dataset before export.")
        del state
    path = base_path()
    tts = load_model(path)
    speaker = speaker_vector(tts, args.data/"ref_clip.wav")
    if args.epoch:
        params = attach(tts.model)
        restore_adapter(params, epoch_dir/"adapters.safetensors")
        del params
    tts.model.eval()
    baseline = not args.epoch
    out = args.run / "audio" / ("base" if baseline else f"epoch-{args.epoch:02d}") / f"seed-{args.seed}"
    scripts = {"slide": chunks((args.data/"slide_script.txt").read_text(encoding="utf-8")), "business": BUSINESS}
    scripts["unseen-symbols"] = ["On HTTP/2, the gRPC gateway running v2.4 reported 12.5ms at P99.",
                                 "The AWS dashboard recorded 99.99% availability across three regions."]
    scripts["unseen-spoken"] = ["On H T T P two, the G R P C gateway running version two point four reported twelve point five milliseconds at the ninety-ninth percentile.",
                                "The A W S dashboard recorded ninety-nine point ninety-nine percent availability across three regions."]
    icl = prompt(tts, args.data)
    for task, lines in scripts.items():
        render(tts, lines, out/f"{task}-icl.wav", args.seed, icl)
    if baseline:
        render(tts, PROBES, out/"control-xvector.wav", args.seed, prompt(tts, args.data, True))
    ids = tts._tokenize_texts([tts._build_assistant_text(validation["text"])])[0]
    codes = tts.model.speech_tokenizer.encode(wave, sr=sr).audio_codes[0][:4].long()
    reference = tuple(x.detach().cpu() for x in forward_logits(tts.model, ids, codes, speaker))
    # Reload checks use the real class and files; the published Base and adapters stay independently usable.
    with tempfile.TemporaryDirectory(dir=args.run) as scratch:
        dest = Path(scratch) / "custom_voice"
        export_custom(tts.model, speaker, name, path, dest)
        del tts, icl
        clear()
        named = load_model(dest)
        with safe_open(str(dest/"model.safetensors"), framework="pt") as f:
            assert set(f.keys()) == set(named.model.state_dict())
        saved_speaker = named.model.talker.get_input_embeddings().weight[SPEAKER_ID]
        torch.testing.assert_close(speaker.reshape(-1), saved_speaker)
        check_logits(reference, forward_logits(named.model, ids, codes, saved_speaker))
        if baseline:
            render(named, PROBES, out/"control-zero-custom.wav", args.seed)
        else:
            for task, lines in scripts.items():
                render(named, lines, out/f"{task}-custom.wav", args.seed)
            if args.keep_custom:
                destination = args.run / f"custom-epoch-{args.epoch:02d}"
                if not destination.exists():
                    dest.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-custom", action="store_true")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    evaluate(args)
