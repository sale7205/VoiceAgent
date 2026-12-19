"""Qwen 0.1.1 single-example teacher forcing and portable talker adapters."""
from pathlib import Path
from unittest.mock import patch
import json
import math
import shutil

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

BASE_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
BASE_REV = "fd4b254389122332181a7c3db7f27e918eec64e3"
LANGUAGE = "Auto"  # No language ID in the prefix, for both training and inference.
SPEAKER_ID = 3000  # Unused codec embedding row that stores the new voice.


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.scale = 32 / rank
        self.dropout = nn.Dropout(0.05)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            delta = F.linear(F.linear(self.dropout(x.float()), self.lora_A), self.lora_B)
        return base + (delta * self.scale).to(base.dtype)

    @torch.no_grad()
    def merged(self):
        with torch.autocast(self.base.weight.device.type, enabled=False):
            weight = self.base.weight.float() + self.scale * (self.lora_B @ self.lora_A)
            self.base.weight.copy_(weight)
        return self.base


def attach(model):
    model.requires_grad_(False)
    for block in model.talker.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            layer = getattr(block.self_attn, name)
            assert isinstance(layer, nn.Linear)
            setattr(block.self_attn, name, LoRALinear(layer))
    params = dict((k, p) for k, p in model.named_parameters() if p.requires_grad)
    assert len(params) == 224 and sum(p.numel() for p in params.values()) == 6422528
    assert all(k.startswith("talker.model.layers.") and ".self_attn." in k for k in params)
    return params


def restore_adapter(params, path):
    state = load_file(str(path))
    assert state.keys() == params.keys(), "Adapter keys do not match the base model."
    with torch.no_grad():
        for k, value in state.items():
            assert params[k].shape == value.shape
            params[k].copy_(value)


def prefix(model, text_ids, speaker):
    """Offline x-vector prompt through codec BOS, identical for training and named-voice inference."""
    t, c, tc = model.talker, model.config, model.config.talker_config
    def ids(values):
        return text_ids.new_tensor([values])
    def text_embed(x):
        return t.text_projection(t.get_text_embeddings()(x))
    codec = t.get_input_embeddings()
    bos, eos, pad = text_embed(ids([c.tts_bos_token_id, c.tts_eos_token_id, c.tts_pad_token_id])).chunk(3, 1)
    tags = codec(ids([tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]))
    codec_pad, codec_bos = codec(ids([tc.codec_pad_id, tc.codec_bos_id])).chunk(2, 1)
    inputs = torch.cat([
        text_embed(text_ids[:, :3]), tags + pad, speaker.reshape(1, 1, -1) + pad,
        codec_pad + bos, text_embed(text_ids[:, 3:-5]) + codec_pad,
        eos + codec_pad, pad + codec_bos,
    ], dim=1)
    return inputs, pad


@torch.no_grad()
def verify_prefix(model, text_ids, speaker):
    """Capture the released inference code's actual prefill before sampling any tokens."""
    class Captured(Exception):
        pass
    observed = {}
    def capture(**kwargs):
        observed.update(kwargs)
        raise Captured()
    prompt = dict(ref_spk_embedding=[speaker], ref_code=None, x_vector_only_mode=[True], icl_mode=[False])
    with patch.object(model.talker, "generate", side_effect=capture):
        try:
            model.generate(input_ids=[text_ids], languages=[LANGUAGE], voice_clone_prompt=prompt,
                           non_streaming_mode=True)
        except Captured:
            pass
    inputs, pad = prefix(model, text_ids, speaker)
    torch.testing.assert_close(inputs, observed["inputs_embeds"])
    torch.testing.assert_close(pad, observed["tts_pad_embed"])


def forward_logits(model, text_ids, codes, speaker):
    """codes is [frames, 16]. There is no batch padding at batch size one."""
    talker = model.talker
    prefill, pad = prefix(model, text_ids, speaker)
    books = [talker.get_input_embeddings()(codes[:, 0])]
    for group, embed in enumerate(talker.code_predictor.get_input_embeddings(), start=1):
        books.append(embed(codes[:, group]))
    frames = torch.stack(books, dim=0).sum(0).unsqueeze(0) + pad
    inputs = torch.cat([prefill, frames], dim=1)
    out = talker(inputs_embeds=inputs, attention_mask=torch.ones_like(inputs[..., 0], dtype=torch.long),
                 output_hidden_states=True, use_cache=False, return_dict=True)
    bos_index = prefill.size(1) - 1
    # BOS predicts frame 0. The final consumed frame predicts EOS.
    main = out.logits[0, bos_index:]
    prior = out.hidden_states[0][-1][0, bos_index:-1]
    # One prediction per residual book. Head j sees prior state, then books 0..j.
    # Request logits directly so the library never shifts labels across codebooks.
    predictor_inputs = [prior[:, None, :], talker.get_input_embeddings()(codes[:, :1])]
    other_embeddings = talker.code_predictor.get_input_embeddings()
    for group in range(1, codes.size(1) - 1):
        predictor_inputs.append(other_embeddings[group - 1](codes[:, group:group + 1]))
    residual = talker.code_predictor.forward_finetune(
        inputs_embeds=torch.cat(predictor_inputs, dim=1), labels=None, use_cache=False,
    ).logits
    assert main.size(0) == len(codes) + 1 and residual.shape[:2] == codes[:, 1:].shape
    return main, residual


def losses(model, text_ids, codes, speaker):
    main, residual = forward_logits(model, text_ids, codes, speaker)
    target = torch.cat([codes[:, 0], codes.new_tensor([model.talker.config.codec_eos_token_id])])
    first = F.cross_entropy(main.float(), target)
    rest = F.cross_entropy(residual.float().flatten(0, 1), codes[:, 1:].reshape(-1))
    return first, rest


@torch.no_grad()
def export_custom(model, speaker, name, base_dir, out_dir):
    """Use a disposable, freshly loaded Base+adapter model for this destructive in-memory merge."""
    out_dir = Path(out_dir)
    out_dir.mkdir()
    for p in Path(base_dir).iterdir():
        if p.name.startswith(".") or p.name in {"model.safetensors", "config.json"}:
            continue
        if p.is_dir():
            shutil.copytree(p, out_dir / p.name)
        else:
            shutil.copy2(p, out_dir / p.name)
    cfg = json.loads((Path(base_dir) / "config.json").read_text())
    cfg["tts_model_type"] = "custom_voice"
    cfg["talker_config"].update(spk_id={name: SPEAKER_ID}, spk_is_dialect={name: False})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    for block in model.talker.model.layers:
        for name, child in list(block.self_attn.named_children()):
            if isinstance(child, LoRALinear):
                setattr(block.self_attn, name, child.merged())
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
             if not k.startswith("speaker_encoder.")}
    assert all(".lora_" not in k and ".base." not in k for k in state)
    state["talker.model.codec_embedding.weight"][SPEAKER_ID].copy_(speaker.detach().cpu().reshape(-1))
    save_file(state, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
