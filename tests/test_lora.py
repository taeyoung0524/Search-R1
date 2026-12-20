"""Unit tests for verl/utils/lora.py (LoRA settings + merging peft weights into HF names for vLLM).

verl itself is not imported (the module is loaded from its file). The merge tests need torch, transformers
and peft; they are skipped when those are missing.
    python -m unittest tests/test_lora.py
"""
import importlib.util
import os
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verl', 'utils', 'lora.py')
_spec = importlib.util.spec_from_file_location('lora', _PATH)
lora = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lora)

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, get_peft_model
    HAVE_PEFT = True
except ImportError:
    HAVE_PEFT = False


class TestSettings(unittest.TestCase):

    def test_disabled(self):
        self.assertIsNone(lora.lora_settings({}))
        self.assertIsNone(lora.lora_settings({'lora_rank': 0}))
        self.assertIsNone(lora.lora_settings({'lora_rank': None}))

    def test_defaults(self):
        s = lora.lora_settings({'lora_rank': 32})
        self.assertEqual(s, {'r': 32, 'alpha': 32.0, 'target_modules': 'all-linear'})

    def test_alpha_and_list_targets(self):
        s = lora.lora_settings({'lora_rank': 8, 'lora_alpha': 16, 'target_modules': ('q_proj', 'v_proj')})
        self.assertEqual(s, {'r': 8, 'alpha': 16.0, 'target_modules': ['q_proj', 'v_proj']})

    def test_no_lora_keys_returns_same_dict(self):
        sd = {'model.layers.0.mlp.up_proj.weight': object()}
        self.assertIs(lora.merge_lora_state_dict(sd, 1.0), sd)


def tiny_qwen(dtype):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    return cfg, Qwen2ForCausalLM(cfg).to(dtype).eval()


def with_lora(model, r=4, alpha=8.0):
    """fsdp_workers 와 같은 방식: all-linear LoRA, 학습하는 LoRA 가중치만 fp32, B 를 0 이 아니게 채움."""
    peft_model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, bias='none',
                                                  target_modules='all-linear', task_type='CAUSAL_LM'))
    torch.manual_seed(1)
    for n, p in peft_model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            if 'lora_B' in n:
                p.data.normal_(0, 0.5)   # 학습된 것처럼
    return peft_model.eval()


@unittest.skipUnless(HAVE_PEFT, 'needs torch, transformers, peft')
class TestMerge(unittest.TestCase):

    def test_keys_match_hf_and_logits_match_peft(self):
        cfg, base = tiny_qwen(torch.float32)
        hf_keys = set(base.state_dict())
        peft_model = with_lora(base, r=4, alpha=8.0)
        merged = lora.merge_lora_state_dict(peft_model.state_dict(), 8.0 / 4)
        self.assertEqual(set(merged), hf_keys)          # vLLM 이 읽는 원래 HF 이름과 정확히 같음
        self.assertFalse(any('lora' in k or 'base_layer' in k for k in merged))

        fresh = Qwen2ForCausalLM(cfg).eval()
        fresh.load_state_dict(merged, strict=True)
        ids = torch.randint(0, 64, (2, 7))
        with torch.no_grad():
            expected = peft_model(input_ids=ids).logits
            got = fresh(input_ids=ids).logits
        self.assertTrue(torch.allclose(expected, got, atol=1e-4), (expected - got).abs().max())

    def test_same_as_peft_merge_and_unload(self):
        _, base = tiny_qwen(torch.float32)
        peft_model = with_lora(base, r=4, alpha=16.0)
        merged = lora.merge_lora_state_dict(peft_model.state_dict(), 16.0 / 4)
        reference = peft_model.merge_and_unload().state_dict()
        for k, v in reference.items():
            self.assertTrue(torch.allclose(merged[k].float(), v.float(), atol=1e-5), k)

    def test_lora_changes_only_target_weights(self):
        _, base = tiny_qwen(torch.float32)
        before = {k: v.clone() for k, v in base.state_dict().items()}
        peft_model = with_lora(base)
        merged = lora.merge_lora_state_dict(peft_model.state_dict(), 2.0)
        changed = {k for k in before if not torch.equal(before[k], merged[k])}
        self.assertIn('model.layers.0.self_attn.q_proj.weight', changed)
        self.assertIn('model.layers.1.mlp.down_proj.weight', changed)
        self.assertNotIn('model.layers.0.self_attn.q_proj.bias', changed)   # bias 는 이름만 바뀜
        self.assertNotIn('model.embed_tokens.weight', changed)
        self.assertNotIn('model.norm.weight', changed)

    def test_bf16_base_keeps_dtype(self):
        _, base = tiny_qwen(torch.bfloat16)
        peft_model = with_lora(base)
        sd = peft_model.state_dict()
        self.assertEqual(sd['base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight'].dtype,
                         torch.float32)
        merged = lora.merge_lora_state_dict(sd, 2.0)
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in merged.values()))

    def test_zero_b_is_identity(self):
        # 학습 시작 시점 (B=0): 합쳐도 원래 가중치 그대로 -> 첫 롤아웃은 원래 모델과 같음
        _, base = tiny_qwen(torch.float32)
        before = {k: v.clone() for k, v in base.state_dict().items()}
        peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules='all-linear',
                                                     task_type='CAUSAL_LM'))
        merged = lora.merge_lora_state_dict(peft_model.state_dict(), 1.0)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, merged[k]), k)


if __name__ == '__main__':
    unittest.main()
