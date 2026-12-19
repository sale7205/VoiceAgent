"""Fast CPU checks against the actual pinned Qwen classes. No model download."""
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
from audiocodex_model import LoRALinear, SPEAKER_ID, export_custom, forward_logits, losses, verify_prefix
from audiocodex_eval import check_logits
from audiocodex_speech import join_audio
import numpy as np


def main():
    torch.manual_seed(42)
    tc = dict(hidden_size=32, intermediate_size=64, text_hidden_size=32, text_vocab_size=64,
              vocab_size=3072, head_dim=16, num_attention_heads=2, num_key_value_heads=1,
              num_hidden_layers=2, num_code_groups=16, codec_nothink_id=50, codec_think_bos_id=51,
              codec_think_eos_id=52, codec_pad_id=53, codec_bos_id=54, codec_eos_token_id=55,
              spk_id={}, spk_is_dialect={}, codec_language_id={}, rope_scaling=dict(
                  rope_type="default", interleaved=True, mrope_section=[3, 2, 3]),
              code_predictor_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=16, num_code_groups=16, layer_types=["full_attention"]))
    cfg = Qwen3TTSConfig(talker_config=tc, speaker_encoder_config={"enc_dim":32}, tts_model_type="custom_voice",
                        tts_pad_token_id=11, tts_bos_token_id=12, tts_eos_token_id=13)
    model = Qwen3TTSForConditionalGeneration(cfg).requires_grad_(False).eval()
    ids = torch.arange(15)[None, :]
    speaker = torch.randn(32)
    codes = torch.randint(0, 32, (6,16))
    verify_prefix(model, ids, speaker)
    attn = model.talker.model.layers[0].self_attn
    attn.q_proj = LoRALinear(attn.q_proj)
    model.eval()
    main_logits, residual = forward_logits(model, ids, codes, speaker)
    changed = codes.clone()
    changed[2,1:] = (changed[2,1:] + 1) % 32
    modified, mod_residual = forward_logits(model, ids, changed, speaker)
    torch.testing.assert_close(main_logits[:3], modified[:3])
    torch.testing.assert_close(residual[2,0], mod_residual[2,0])
    first, rest = losses(model, ids, codes, speaker)
    expected = torch.cat([codes[:,0], torch.tensor([55])])
    torch.testing.assert_close(first, -main_logits.log_softmax(-1)[torch.arange(7),expected].mean())
    exp_rest = -residual.log_softmax(-1).gather(-1,codes[:,1:,None]).mean()
    torch.testing.assert_close(rest, exp_rest)
    model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.talker.train()
    model.talker.code_predictor.eval()
    train_first, train_rest = losses(model, ids, codes, speaker)
    (train_first + 0.3 * train_rest).backward()
    model.eval()
    assert attn.q_proj.lora_B.grad.abs().sum() > 0
    with torch.no_grad():
        attn.q_proj.lora_B.normal_(std=0.01)
        reference = forward_logits(model,ids,codes,speaker)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/"base"
            base.mkdir()
            native = dict(talker_config=tc, speaker_encoder_config={"enc_dim": 32},
                          tts_model_type="base", tts_pad_token_id=11, tts_bos_token_id=12, tts_eos_token_id=13)
            (base/"config.json").write_text(json.dumps(native))
            dest = Path(tmp)/"custom"
            export_custom(model,speaker,"test_voice",base,dest)
            reloaded = Qwen3TTSForConditionalGeneration(Qwen3TTSConfig.from_dict(
                json.loads((dest/"config.json").read_text()))).eval()
            assert list(reloaded.get_supported_speakers()) == ["test_voice"]
            reloaded.load_state_dict(load_file(str(dest/"model.safetensors")), strict=True)
            saved = reloaded.talker.get_input_embeddings().weight[SPEAKER_ID]
            torch.testing.assert_close(saved,speaker)
            check_logits(reference,forward_logits(reloaded,ids,codes,saved))
    wav = np.r_[np.zeros(100),np.ones(100),np.zeros(100)]
    assert len(join_audio([wav,wav],1000,[0.25])) == 650
    print("Native prefill, causal frame and book targets, backward, merge/reload and stitching passed.")


if __name__ == "__main__":
    main()
