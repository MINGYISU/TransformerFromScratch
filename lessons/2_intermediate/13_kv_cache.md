# I13 · The KV cache

**Track: 🟡 Intermediate**

> In one sentence: while generating, the keys and values of the tokens we already have never change, so we **store** them and, for each
> new token, compute only that one token's query, key and value.

## The idea

Generation ([B18](../1_basic/18_generation.md)) runs the whole model on the whole text for every new token. But look at attention
([B13](../1_basic/13_attention.md)): token $i$ uses its own query $q_i$ and the keys and values of tokens $1 \dots i$. Because of the causal mask
([B14](../1_basic/14_masks.md)), token $i$ never depends on later tokens, so **$k_j$ and $v_j$ of earlier tokens are the same at every step**.
We were recomputing them again and again.

The fix: keep them in memory.

1. **Prefill:** run the prompt once, and save every layer's $K$ and $V$.
2. **Decode:** for each new token, compute only its $q, k, v$; append $k, v$ to the saved ones; attend over everything saved; produce one row of logits.

The model's output is **exactly the same**. Only the wasted work disappears.

## By hand

Count how many tokens go through the model to write a text of $T$ tokens:

- without cache: $1 + 2 + 3 + \dots + T = \frac{T(T+1)}{2}$ token-passes
- with cache: $T$ token-passes

For $T = 100$: 5,050 against 100, about 50 times fewer. (Attention still reads all earlier keys and values, so real speed-ups are smaller, but we stop redoing everything else.)

**The price is memory.** For each token we keep one $k$ and one $v$ vector in every layer:

```math
\text{cache bytes per token} = 2 \times \text{layers} \times E \times \text{bytes per number}
```

A 7B-class model (32 layers, $E = 4096$, 2 bytes per number) needs $2 \times 32 \times 4096 \times 2 = 0.5$ MB **per token**,
so a 4,096-token chat holds 2 GB of cache, per user. This is why real models shrink the cache (grouped-query attention
[A01](../3_advanced/01_grouped_query_attention.md), latent attention [A02](../3_advanced/02_multi_head_latent_attention.md)).

## Code

[`models/example/kv_cache.py`](../../models/example/kv_cache.py). Inside a block, the only change is the line that appends to the cache,
and a mask that lets the new token see everything before it:

```python
import math
import torch
from modules.function import softmax, linear

def block_forward_cached(block, x, cache, num_heads):      # x holds only the NEW tokens [B, t, E]
    B, t, E = x.shape
    Dh = E // num_heads
    h = block.ln1(x)
    q, k, v = linear(h, block.attn.qkv_proj.W, block.attn.qkv_proj.b).chunk(3, dim=-1)
    q, k, v = (a.view(B, t, num_heads, Dh).transpose(1, 2) for a in (q, k, v))
    if cache is not None:
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)   # <- the cache
    scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
    past = k.shape[2] - t                                   # new token i may see keys 0 .. past+i
    future = torch.arange(k.shape[2]) > (past + torch.arange(t)).unsqueeze(-1)
    out = softmax(scores.masked_fill(future, -float('inf'))) @ v
    x = x + linear(out.transpose(1, 2).reshape(B, t, E), block.attn.out_proj.W, block.attn.out_proj.b)
    return x + block.mlp(block.ln2(x)), (k, v)
```

`forward_cached` runs all blocks (and takes position embeddings from where the cache stopped), and `generate_cached` feeds one token per step.

## Try it

First the claim: cached and normal give the same logits.

```python
from models.example.model import MyGPT
from models.example.kv_cache import forward_cached, generate_cached

torch.manual_seed(0)
model = MyGPT(max_seq_length=100, embed_dim=32, num_layers=2, num_heads=2)
ids, _ = model.tokenizer.tokenize(['apple', 'fig'], add_eos=False)

full = model(ids)                                          # normal: everything at once
logits_a, cache = forward_cached(model, ids[:, :3])        # the first 3 tokens...
logits_b, cache = forward_cached(model, ids[:, 3:], cache) # ...then the rest, reusing the cache
print(torch.allclose(torch.cat([logits_a, logits_b], dim=1), full, atol=1e-5))   # True
print(cache[0][0].shape)                                   # keys of layer 1: [batch, heads, tokens so far, head size]
```

Now the speed, on a larger (untrained) model so there is something to save. Both write the same 150 tokens:

```python
import time

big = MyGPT(max_seq_length=200, embed_dim=128, num_layers=4, num_heads=4)
prompt, _ = big.tokenizer.tokenize(['a'], add_eos=False)
with torch.no_grad():
    start = time.time(); slow = big.generate(prompt, max_new_tokens=150, greedy=True); t_slow = time.time() - start
    start = time.time(); fast = generate_cached(big, prompt, max_new_tokens=150);       t_fast = time.time() - start
print(torch.equal(slow, fast), f'{t_slow:.2f}s without cache, {t_fast:.2f}s with cache')
```

The two texts are identical, and the cached one is about 3× faster here (more for longer texts and bigger models).

## Check yourself

1. Why can't we cache the *queries* too?

<details><summary>Answer</summary>

A query is only used by its own token, at the step when that token is the newest one. After that nobody needs it again. Keys and values are used by *every later token*, so those are worth keeping.
</details>

2. The cache grows with each token. What limits how long a conversation can be?

<details><summary>Answer</summary>

Memory: the cache holds $2 \times \text{layers} \times E$ numbers per token. (And the position embeddings: our model has `max_seq_length`.)
</details>

<details><summary>Going deeper: prefill vs decode</summary>

Real servers distinguish two phases. **Prefill** processes the whole prompt in parallel: lots of arithmetic, fast per token. **Decode** produces one token at a time: little arithmetic per step, but the whole cache must be read from memory every time, so it is limited by memory *speed*. This is why long contexts make generation slow, and why so much research goes into making the cache smaller.
</details>

---
[Course map](../../README.md) · Prev: [I12 · Subword tokenizers (BPE)](12_bpe_tokenizer.md) · Next: [I14 · RMSNorm](14_rmsnorm.md)
