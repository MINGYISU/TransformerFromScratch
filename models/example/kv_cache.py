"""The KV cache: when generating, remember every earlier token's keys and values, and only compute the NEW token.
See lessons/2_intermediate/13_kv_cache.md. Uses the weights of a trained MyGPT; the maths is exactly the same.
"""
import math
import torch
from modules.function import softmax, linear

def block_forward_cached(block, x, cache, num_heads):
    """One transformer block on the NEW tokens only. x [B, t, E]; cache = (K, V) of all earlier tokens, or None.
    Returns the block output [B, t, E] and the updated cache."""
    B, t, E = x.shape
    Dh = E // num_heads
    h = block.ln1(x)
    q, k, v = linear(h, block.attn.qkv_proj.W, block.attn.qkv_proj.b).chunk(3, dim=-1)
    q, k, v = (a.view(B, t, num_heads, Dh).transpose(1, 2) for a in (q, k, v))     # [B, H, t, Dh]
    if cache is not None:                                                             # append to what we remembered
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)                                  # [B, H, t, all tokens so far]
    past = k.shape[2] - t                                                             # new token i may see keys 0 .. past+i
    future = torch.arange(k.shape[2]) > (past + torch.arange(t)).unsqueeze(-1)
    out = softmax(scores.masked_fill(future, -float('inf'))) @ v                      # [B, H, t, Dh]
    out = out.transpose(1, 2).reshape(B, t, E)
    x = x + linear(out, block.attn.out_proj.W, block.attn.out_proj.b)
    x = x + block.mlp(block.ln2(x))
    return x, (k, v)

def forward_cached(model, new_ids, caches=None):
    """Logits for the new tokens only. caches: one (K, V) per block, or None for the very first call."""
    past = 0 if caches is None else caches[0][0].shape[2]
    t = new_ids.shape[1]
    x = model.token_embed[new_ids] + model.pos_embed[past:past + t]                  # positions continue where we stopped
    caches = caches or [None] * model.num_layers
    new_caches = []
    for block, cache in zip(model.blocks.modules, caches):
        x, cache = block_forward_cached(block, x, cache, model.num_heads)
        new_caches.append(cache)
    return model.ln_f(x) @ model.token_embed.t(), new_caches

def generate_cached(model, ids, max_new_tokens=20, eos_token_id=None, greedy=True):
    """Same as MyGPT.generate for one text, but every step feeds only the newest token."""
    logits, caches = forward_cached(model, ids)                    # "prefill": read the whole prompt once
    for _ in range(max_new_tokens):
        probs = softmax(logits[:, -1])
        next_id = probs.argmax(-1, keepdim=True) if greedy else torch.multinomial(probs, 1)
        ids = torch.cat([ids, next_id], dim=-1)
        if next_id.item() == eos_token_id or ids.shape[1] >= model.max_seq_length:
            break
        logits, caches = forward_cached(model, next_id, caches)    # one token in, one set of logits out
    return ids
