"""Modern-LLM pieces (RMSNorm, RoPE, SwiGLU, the pre-norm block) vs PyTorch and Hugging Face's Llama (the answer key)."""
import pytest
import torch
import torch.nn.functional as F
from modules.function import rms_norm, rope_cos_sin, apply_rope, rotate_half, swiglu, silu
from modules.modern import RMSNorm, SwiGLU, RoPEAttention, ModernBlock
from models.modern.model import ModernGPT

torch.manual_seed(0)
x = torch.randn(2, 5, 16)

def test_rms_norm_matches_torch():
    w = torch.randn(16)
    ref = torch.nn.RMSNorm(16, eps=1e-6); ref.weight.data = w.clone()
    assert torch.allclose(rms_norm(x, w, 1e-6), ref(x), atol=1e-6)

def test_rms_norm_by_hand():
    out = rms_norm(torch.tensor([[3., 4.]]), torch.ones(2), eps=0.0)       # rms = sqrt((9+16)/2)
    assert torch.allclose(out, torch.tensor([[3., 4.]]) / (12.5 ** 0.5))

def test_silu_matches_torch():
    assert torch.allclose(silu(x), F.silu(x), atol=1e-6)

def test_rope_scores_depend_only_on_relative_distance():
    q, k = torch.randn(8), torch.randn(8)
    cos, sin = rope_cos_sin(torch.arange(30), 8)
    def score(i, j):
        return (apply_rope(q[None], cos[i:i+1], sin[i:i+1]) * apply_rope(k[None], cos[j:j+1], sin[j:j+1])).sum()
    assert torch.allclose(score(3, 1), score(20, 18), atol=1e-5)          # distance 2 everywhere
    assert torch.allclose(score(10, 10), score(25, 25), atol=1e-5)        # distance 0
    assert not torch.allclose(score(3, 1), score(3, 2), atol=1e-3)

def test_rope_keeps_vector_length():
    cos, sin = rope_cos_sin(torch.arange(5), 16)
    v = torch.randn(5, 16)
    assert torch.allclose(apply_rope(v, cos, sin).norm(dim=-1), v.norm(dim=-1), atol=1e-5)

def test_rope_position_zero_is_identity():
    cos, sin = rope_cos_sin(torch.arange(1), 16)
    v = torch.randn(1, 16)
    assert torch.allclose(apply_rope(v, cos, sin), v)

def test_rope_matches_hf_llama():
    llama = pytest.importorskip('transformers.models.llama.modeling_llama')
    q, k = torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8)
    cos, sin = rope_cos_sin(torch.arange(6), 8)
    ref_q, ref_k = llama.apply_rotary_pos_emb(q, k, cos[None], sin[None])
    assert torch.allclose(apply_rope(q, cos, sin), ref_q, atol=1e-6) and torch.allclose(apply_rope(k, cos, sin), ref_k, atol=1e-6)

def test_swiglu_matches_hf_llama_mlp():
    llama = pytest.importorskip('transformers.models.llama.modeling_llama')
    from transformers import LlamaConfig
    mlp = llama.LlamaMLP(LlamaConfig(hidden_size=16, intermediate_size=40, hidden_act='silu'))
    ours = SwiGLU(16, 40)
    ours.gate.W.data, ours.up.W.data, ours.down.W.data = mlp.gate_proj.weight.data.clone(), mlp.up_proj.weight.data.clone(), mlp.down_proj.weight.data.clone()
    assert torch.allclose(ours(x), mlp(x), atol=1e-5)

def test_modern_block_matches_hf_llama_decoder_layer():
    llama = pytest.importorskip('transformers.models.llama.modeling_llama')
    from transformers import LlamaConfig
    cfg = LlamaConfig(hidden_size=16, intermediate_size=40, num_attention_heads=4, num_key_value_heads=2, hidden_act='silu',
                      rms_norm_eps=1e-6, attention_bias=False, max_position_embeddings=64)
    cfg._attn_implementation = 'eager'
    ref = llama.LlamaDecoderLayer(cfg, layer_idx=0).eval()
    ours = ModernBlock(16, 4, num_kv_heads=2, hidden_dim=40)
    for name, param in [('q_proj', ours.attn.q_proj), ('k_proj', ours.attn.k_proj), ('v_proj', ours.attn.v_proj), ('o_proj', ours.attn.o_proj)]:
        param.W.data = getattr(ref.self_attn, name).weight.data.clone()
    ours.ffn.gate.W.data, ours.ffn.up.W.data, ours.ffn.down.W.data = (ref.mlp.gate_proj.weight.data.clone(), ref.mlp.up_proj.weight.data.clone(), ref.mlp.down_proj.weight.data.clone())
    ours.norm1.weight.data, ours.norm2.weight.data = ref.input_layernorm.weight.data.clone() * 1.3, ref.post_attention_layernorm.weight.data.clone() * 0.7
    ref.input_layernorm.weight.data, ref.post_attention_layernorm.weight.data = ours.norm1.weight.data.clone(), ours.norm2.weight.data.clone()
    pos = torch.arange(5)[None]
    rot = llama.LlamaRotaryEmbedding(config=cfg)
    cos, sin = rot(x, pos)
    mask = torch.triu(torch.full((5, 5), float('-inf')), diagonal=1)[None, None]
    with torch.no_grad():
        expected = ref(x, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))[0]
        assert torch.allclose(ours(x), expected, atol=1e-4)

def test_modern_gpt_runs_and_has_no_position_table():
    model = ModernGPT(max_seq_length=20, embed_dim=16, num_layers=2, num_heads=2)
    ids, _ = model.tokenizer.tokenize(['apple', 'fig'])
    assert model(ids).shape == (2, 6, model.vocab_size)
    assert not hasattr(model, 'pos_embed')

def test_modern_gpt_is_causal():
    model = ModernGPT(max_seq_length=20, embed_dim=16, num_layers=2, num_heads=2)
    ids, _ = model.tokenizer.tokenize(['apple'])
    changed = ids.clone(); changed[0, -1] = 5
    assert torch.allclose(model(ids)[:, :-1], model(changed)[:, :-1], atol=1e-5)
