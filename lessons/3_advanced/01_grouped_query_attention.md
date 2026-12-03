# A01 · Grouped-query attention (GQA)

**Track: 🔴 Advanced**

> In one sentence: let several query heads **share** one key/value head, so the KV cache (the thing that limits long conversations and big batches) shrinks by that factor, with almost no loss in quality.

## Before we start: a quick recap

- **Multi-head attention** ([I04](../2_intermediate/04_multi_head_attention.md)): $H$ heads, each with its own query, key and value vectors of size $D_h = E/H$.
- **The KV cache** ([I13](../2_intermediate/13_kv_cache.md)): to avoid recomputing, we store every token's keys and values in every layer. Bytes per token $= 2 \times \text{layers} \times (\text{K/V heads} \times D_h) \times \text{bytes per number}$.
- **Decoding is memory-bound.** Producing one token does little arithmetic but must *read the whole cache* from memory, so a smaller cache means faster generation and more users per GPU.
- **`RoPEAttention`** ([I17](../2_intermediate/17_modern_block.md)) already has a `num_kv_heads` argument. This lesson explains it.

## The idea

In multi-head attention (MHA) the cache holds $H$ key heads and $H$ value heads. Do we need that many? **Multi-query attention** (MQA, Shazeer 2019) keeps $H$ query heads but only **one** K/V head, shared by all of them: the cache is $H$ times smaller, but quality drops a little and training can be unstable.
**Grouped-query attention** (Ainslie et al., 2023) is the middle path: $H$ query heads, $G$ K/V heads ($1 \le G \le H$), each K/V head shared by a **group** of $H/G$ query heads.

| | query heads | K/V heads | cache size |
|---|---|---|---|
| MHA | $H$ | $H$ | $1\times$ |
| **GQA** | $H$ | $G$ | $G/H$ |
| MQA | $H$ | 1 | $1/H$ |

In the computation, nothing changes except that a key head is **reused**: query heads $0 \dots H/G-1$ all attend to K/V head 0, the next group to K/V head 1, and so on.
The model still has $H$ different *queries*, which decide what to look for, so the heads can still look at different things, just in the same "library" of keys.

An existing MHA model can be converted: average the K and V heads of each group into one, then train a little more ("uptraining", about 5% of the original compute in the paper).

## By hand

$E = 512$, $H = 8$ heads of size $D_h = 64$. Numbers cached **per token and per layer**:

- MHA: $2 \times 8 \times 64 = 1024$
- GQA with $G = 2$: $2 \times 2 \times 64 = 256$ (4× smaller)
- MQA: $2 \times 1 \times 64 = 128$ (8× smaller)

Real models (from their published configurations), in 16-bit numbers:

| model | layers | query heads | K/V heads | head size | cache per token |
|---|---|---|---|---|---|
| LLaMA-2 7B (MHA) | 32 | 32 | 32 | 128 | 512 KB |
| LLaMA-3 8B (GQA) | 32 | 32 | 8 | 128 | 128 KB |
| Qwen2.5 7B (GQA) | 28 | 28 | 4 | 128 | 56 KB |

A 32,000-token context costs 16 GB of cache with the first, and 4 GB with the second.

## Code

The only changes against MHA are in `RoPEAttention` ([`modules/modern.py`](../../modules/modern.py)): the key and value projections are smaller, and each K/V head is repeated for its group of queries:

```python
import torch
from modules.modern import RoPEAttention

# inside RoPEAttention.__init__:
#   self.k_proj = Linear(embed_dim, num_kv_heads * head_dim)       # fewer K/V heads...
#   self.v_proj = Linear(embed_dim, num_kv_heads * head_dim)
# inside forward, after RoPE:
#   k, v = (a.repeat_interleave(H // Hkv, dim=1) for a in (k, v))  # ...each one shared by H/Hkv query heads
#   then ordinary attention on [B, H, T, Dh]

def cache_bytes_per_token(layers, kv_heads, head_dim, bytes_per_number=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_number
```

## Try it

GQA is *exactly* MHA in which the key/value weights of each group are copies of each other:

```python
torch.manual_seed(0)
gqa = RoPEAttention(32, num_heads=4, num_kv_heads=2)
mha = RoPEAttention(32, num_heads=4, num_kv_heads=4)

mha.q_proj.W.data, mha.o_proj.W.data = gqa.q_proj.W.data.clone(), gqa.o_proj.W.data.clone()
for name in ('k_proj', 'v_proj'):                    # copy each shared head to the query heads of its group
    shared = getattr(gqa, name).W.data.view(2, 8, 32)
    getattr(mha, name).W.data = shared.repeat_interleave(2, dim=0).reshape(32, 32).clone()

x = torch.randn(2, 6, 32)
print(torch.allclose(gqa(x), mha(x), atol=1e-5))     # True

print('LLaMA-2 7B :', cache_bytes_per_token(32, 32, 128) // 1024, 'KB per token')    # 512
print('LLaMA-3 8B :', cache_bytes_per_token(32, 8, 128) // 1024, 'KB per token')     # 128
```

Does sharing hurt? We trained our fruit model with 8 query heads and fewer K/V heads (`python -m models.modern.experiments attention`, 5 seeds, 300 steps):

| attention | K/V numbers cached per token and layer | loss at step 100 | final loss | parameters |
|---|---|---|---|---|
| MHA, 8 K/V heads | 128 | 0.41 | 0.16 | 103,936 |
| GQA, 4 K/V heads | 64 | 0.43 | 0.16 | 95,744 |
| GQA, 2 K/V heads | 32 | 0.46 | 0.16 | 91,648 |
| MQA, 1 K/V head | 16 | 0.53 | 0.16 | 89,600 |

All end at the same loss (our task is easy), but the **early** loss shows the cost: the fewer K/V heads, the slower the start. The cache shrinks 8× and the model also needs fewer parameters.
At real scale, GQA with 4 to 8 K/V heads is typically within noise of MHA on benchmarks, and MQA is a bit worse.

## Check yourself

1. In GQA, can two query heads of the same group look at *different* tokens?

<details><summary>Answer</summary>

Yes. They share keys and values, but have different queries, so they compute different attention weights over the same keys and can pick different tokens.
</details>

2. Why must $G$ divide $H$?

<details><summary>Answer</summary>

Each K/V head serves a group of exactly $H/G$ query heads; unequal groups would make the tensor shapes irregular (and the saving uneven across GPUs when heads are split among them).
</details>

<details><summary>Going deeper: where this stops</summary>

GQA can only shrink the cache down to one head's worth ($G = 1$), at a quality cost. **Multi-head latent attention** ([A02](02_multi_head_latent_attention.md)) goes further, by compressing K and V together into a small latent vector, while keeping a separate key per head.
Cache size is also attacked from other directions: quantising the cache to 8 or 4 bits, sliding-window attention (only keep the last $W$ tokens), and paging the cache in blocks (vLLM's PagedAttention).
</details>

---
[Course map](../../README.md) · Next: [A02 · Multi-head latent attention (MLA)](02_multi_head_latent_attention.md)
