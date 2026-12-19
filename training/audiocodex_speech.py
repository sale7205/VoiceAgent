"""Model loading and text-to-speech, shared by evaluation and speak.py."""
import re

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from audiocodex_model import LANGUAGE


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(path, device=None):
    device = device or pick_device()
    # T4 has no native bf16, so CUDA uses fp16. Other devices use full precision.
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    return Qwen3TTSModel.from_pretrained(str(path), device_map=device, dtype=dtype, attn_implementation="sdpa")


def chunks(paragraph):
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
        if not sentence:
            continue
        if len(sentence.split()) <= 30:
            parts.append(sentence)
            continue
        clauses = re.split(r"(?<=[,;:])\s+|(?<=—)(?=\S)", sentence)
        current = ""
        for clause in clauses:
            if current and len((current + " " + clause).split()) > 25:
                parts.append(current)
                current = ""
            current = (current + " " + clause).strip()
        if current:
            parts.append(current)
    return parts


def join_audio(waves, sr, pauses):
    """Estimate existing quiet edges in 10ms windows and add only the missing pause."""
    pieces = []
    edges = []
    for wave in waves:
        w = np.array(wave, dtype=np.float32, copy=True)
        if not len(w) or not np.isfinite(w).all() or np.max(np.abs(w)) < 1e-5:
            raise ValueError("Empty, silent or nonfinite synthesis")
        width = max(1, round(sr * 0.01))
        frames = np.pad(w, (0, -len(w) % width)).reshape(-1, width)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        active = np.flatnonzero(rms > max(1e-5, rms.max() * 0.03))
        edges.append((int(active[0] * width), max(0, len(w) - int((active[-1]+1)*width))))
        fade = min(width, len(w)//2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            w[:fade] *= ramp
            w[-fade:] *= ramp[::-1]
        pieces.append(w)
    result = []
    for i, w in enumerate(pieces):
        if i:
            missing = round(sr * pauses[i-1]) - edges[i-1][1] - edges[i][0]
            result.append(np.zeros(max(0, missing), dtype=np.float32))
        result.append(w)
    return np.concatenate(result)


def render(tts, texts, dest, seed, voice=None):
    """Speak each text in turn. Without a voice-clone prompt, use the model's own fine-tuned speaker."""
    waves = []
    sr = None
    speaker = None if voice is not None else list(tts.get_supported_speakers())[0]
    for i, text in enumerate(texts):
        torch.manual_seed(seed + i)
        kwargs = dict(text=text, language=LANGUAGE, non_streaming_mode=True,
                      do_sample=True, temperature=0.9, top_k=50, top_p=1.0,
                      subtalker_dosample=True, subtalker_temperature=0.9,
                      subtalker_top_k=50, subtalker_top_p=1.0)
        if voice is None:
            audio, rate = tts.generate_custom_voice(speaker=speaker, **kwargs)
        else:
            audio, rate = tts.generate_voice_clone(voice_clone_prompt=voice, **kwargs)
        if sr is not None and sr != rate:
            raise ValueError("Sample rate changed between chunks")
        sr = rate
        waves.append(audio[0])
    pauses = [0.35 if text.endswith((".", "?", "!")) else 0.22 for text in texts]
    full = join_audio(waves, sr, pauses)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, full, sr, subtype="PCM_16")
    print(f"{dest.name}: {len(full)/sr:.1f}s", flush=True)
