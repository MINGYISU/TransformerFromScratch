"""Grouped-query attention, latent attention and mixture of experts (lessons A01-A03)."""
import torch
from modules.function import softmax
from modules.modern import RoPEAttention, SwiGLU, ModernBlock
from modules.mla import LatentAttention
from modules.moe import MoE

torch.manual_seed(0)
x = torch.randn(2, 6, 32)

def test_gqa_equals_mha_with_shared_key_value_heads():
    gqa = RoPEAttention(32, num_heads=4, num_kv_heads=2)
    mha = RoPEAttention(32, num_heads=4, num_kv_heads=4)
    mha.q_proj.W.data, mha.o_proj.W.data = gqa.q_proj.W.data.clone(), gqa.o_proj.W.data.clone()
    for name in ('k_proj', 'v_proj'):                       # copy each shared head to every query head of its group
        w = getattr(gqa, name).W.data.view(2, 8, 32).repeat_interleave(2, dim=0).reshape(32, 32)
        getattr(mha, name).W.data = w.clone()
    assert torch.allclose(gqa(x), mha(x), atol=1e-5)

def test_gqa_has_fewer_key_value_parameters():
    full, grouped, multi_query = (RoPEAttention(32, 4, kv) for kv in (4, 2, 1))
    assert full.k_proj.W.numel() == 2 * grouped.k_proj.W.numel() == 4 * multi_query.k_proj.W.numel()

def test_latent_attention_absorbed_equals_expanded():
    attn = LatentAttention(32, num_heads=4, latent_dim=8, rope_dim=8)
    assert torch.allclose(attn(x), attn.forward_absorbed(x), atol=1e-5)

def test_latent_attention_is_causal_and_cache_is_small():
    attn = LatentAttention(32, num_heads=4, latent_dim=8, rope_dim=8)
    changed = x.clone(); changed[:, -1] += 1
    assert torch.allclose(attn(x)[:, :-1], attn(changed)[:, :-1], atol=1e-5)
    assert attn.cache_per_token() == 16 < 2 * 4 * 8

def test_moe_with_all_experts_is_the_weighted_sum_of_all_experts():
    moe = MoE(32, 16, n_routed=3, top_k=3)
    weights = softmax(moe.router(x))
    expected = sum(weights[..., e:e + 1] * expert(x) for e, expert in enumerate(moe.experts.modules))
    assert torch.allclose(moe(x), expected, atol=1e-5)

def test_moe_dispatch_matches_a_slow_loop_over_tokens():
    moe = MoE(32, 16, n_routed=4, top_k=2)
    out = moe(x)
    for b in range(2):
        for t in range(6):
            token = x[b, t]
            probs = softmax(moe.router(token))
            top = probs.topk(2).indices
            w = probs[top] / probs[top].sum()
            expected = sum(w[i] * moe.experts.modules[int(e)](token) for i, e in enumerate(top))
            assert torch.allclose(out[b, t], expected, atol=1e-5)

def test_shared_experts_see_every_token():
    moe = MoE(32, 16, n_routed=2, top_k=1, n_shared=1)
    for expert in moe.experts.modules:
        expert.down.W.data.zero_()                         # silence the routed experts
    assert torch.allclose(moe(x), moe.shared.modules[0](x), atol=1e-6)

def test_aux_loss_is_one_when_balanced_and_bias_moves_toward_balance():
    moe = MoE(32, 16, n_routed=4, top_k=1)
    moe.last_counts = torch.tensor([10., 0., 5., 5.])
    moe.balance = 'bias'
    moe.update_bias(0.1)
    assert moe.selection_bias[0] < 0 < moe.selection_bias[1]       # overloaded expert 0 becomes less attractive
    moe.router.W.data.zero_()                                      # all tokens tie: any routing, uniform probabilities
    moe(x)
    assert moe.aux_loss.item() >= 1 - 1e-6

def test_moe_inside_a_block_and_gradients_reach_every_used_expert():
    block = ModernBlock(32, 4, ffn=MoE(32, 16, n_routed=4, top_k=2))
    block(x).sum().backward()
    assert block.ffn.router.W.grad is not None
    assert sum(e.down.W.grad is not None for e in block.ffn.experts.modules) >= 2
