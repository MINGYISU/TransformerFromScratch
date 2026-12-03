# A02 · Multi-head latent attention (MLA)

**Track: 🔴 Advanced**

> In one sentence: instead of caching every head's keys and values, compress them into **one small latent vector per token**, cache only that, and recover the keys and values with up-projection matrices that can be
> *absorbed* into the query and output, so attention runs directly on the compressed cache.

## Before we start: a quick recap

- **The KV cache** ([I13](../2_intermediate/13_kv_cache.md)) holds keys and values for every token and layer, and dominates memory in long-context serving.
- **GQA** ([A01](01_grouped_query_attention.md)) shrinks it by sharing K/V heads, at some cost in quality.
- **A linear layer is a matrix** ([B05](../1_basic/05_linear_layer.md)), and a chain of two linear layers is one matrix, so $W_2 (W_1 x) = (W_2 W_1)\, x$. Matrix products can be re-ordered, which is the whole trick of this lesson.
- **RoPE** ([I15](../2_intermediate/15_rope.md)) rotates queries and keys by their position. The score $q_m \cdot k_n$ then depends on $m - n$.

## The idea

DeepSeek-V2 (2024) asked: why store $H$ keys and $H$ values per token if they are all computed from the same input vector $x$ of size $E$? Store a **compressed** version, a *latent* $c$ of size $r \ll H D_h$:

```math
c_t = W_{\text{down}}\, x_t \qquad k_t = W_{UK}\, c_t \qquad v_t = W_{UV}\, c_t
```

Only $c_t$ goes in the cache. (This is a *low-rank* factorisation of the key and value projections, the same shape of idea as LoRA, [I20](../2_intermediate/20_lora.md), but used inside the architecture from the start.)
One latent is shared by the keys and values of **all** heads, but each head has its own rows in $W_{UK}$ and $W_{UV}$, so heads still have different keys. That is the difference from GQA.

**The absorption trick.** To score query $q$ against a cached token, normally we would decompress $k = W_{UK} c$ and compute $q \cdot k$. But

```math
q \cdot (W_{UK}\, c) = (W_{UK}^\top q) \cdot c
```

so we can instead move the *query* into latent space once, and take dot products directly with the cached latents $c$: we never build $k$. The same works for the values: $\sum_j a_j\, (W_{UV} c_j) = W_{UV} \sum_j a_j c_j$,
so we mix the latents first and decompress **once** at the end.

**The RoPE problem.** RoPE puts a position-dependent rotation $R$ between the query and the key: $q^\top R_{m-n}\, W_{UK}\, c_n$. The rotation depends on the distance, so we cannot fold $W_{UK}$ into $q$ any more. The fix, **decoupled RoPE**, splits every query and key into two parts:
a *content* part (no rotation, goes through the latent) and a small *position* part (rotated, and a single one shared by all heads). The score is the sum of the two dot products, and the cache holds $c_t$ plus the small rotated key.

```math
\text{cache per token and layer} = r + d_{\text{rope}}
\qquad\text{instead of}\qquad 2\,H\,D_h
```

## By hand

DeepSeek-V3's configuration: $H = 128$ heads, $D_h = 128$, latent $r = 512$, rope part $d_{\text{rope}} = 64$, 61 layers, 2 bytes per number.

- MHA: $2 \times 128 \times 128 = 32{,}768$ numbers per layer, so $\times 61 \times 2$ bytes $= 4.0$ MB per token.
- MLA: $512 + 64 = 576$ numbers per layer, so $\times 61 \times 2$ bytes $= 70$ KB per token.

A 57× reduction, much more than GQA's 4–8×. Our toy: $H = 4$, $D_h = 8$, $r = 8$, $d_{\text{rope}} = 8$: MHA caches 64 numbers, MLA 16.

## Code

`LatentAttention` in [`modules/mla.py`](../../modules/mla.py). The two forward passes are mathematically equal; the second never builds a key or value:

```python
import torch
from modules.mla import LatentAttention

# the straightforward way: decompress, then ordinary attention
#   latent = self.kv_down(x)                          # [B, T, r]       <- the only thing we would cache (plus the rope key)
#   k_content = self.k_up(latent);  v = self.v_up(latent)
#   scores = q_content @ k_content^T  +  q_rope @ k_rope^T

# the absorbed way: attend on the latent directly
#   q_latent = einsum(q_content, W_uk)                # the query, moved into latent space: [B, H, T, r]
#   scores   = q_latent @ latent^T  +  q_rope @ k_rope^T
#   mixed    = softmax(scores) @ latent               # mix the compressed values...
#   out      = einsum(mixed, W_uv)                    # ...and decompress them once, at the end
```

## Try it

```python
torch.manual_seed(0)
attn = LatentAttention(embed_dim=32, num_heads=4, latent_dim=8, rope_dim=8)
x = torch.randn(2, 6, 32)

print(torch.allclose(attn(x), attn.forward_absorbed(x), atol=1e-5))    # True: same result, no keys or values built
print('cached per token and layer:', attn.cache_per_token(), 'instead of', 2 * 4 * 8)    # 16 vs 64

# the real DeepSeek-V3 shapes
layers, heads, head_dim, latent, rope = 61, 128, 128, 512, 64
mha_bytes = 2 * layers * heads * head_dim * 2
mla_bytes = layers * (latent + rope) * 2
print(f'MHA {mha_bytes / 1e6:.1f} MB per token, MLA {mla_bytes / 1e3:.0f} KB per token, {mha_bytes // mla_bytes}x smaller')
```

Quality on the fruit task, next to GQA, with the same 8 heads of size 8 (`python -m models.modern.experiments attention`):

| attention | numbers cached per token and layer | loss at step 100 | final loss |
|---|---|---|---|
| MHA | 128 | 0.41 | 0.16 |
| GQA, 2 K/V heads | 32 | 0.46 | 0.16 |
| **latent**, $r = 16$ | 24 | 0.53 | 0.16 |
| **latent**, $r = 8$ | 16 | 0.59 | 0.16 |
| MQA, 1 K/V head | 16 | 0.53 | 0.16 |

At this size, with no pressure on quality, GQA wins on the speed of learning. MLA's argument is made at scale: DeepSeek-V2 reports it matching or beating MHA on benchmarks while caching 93% less. Treat our table as proof that the
mechanism trains, not as evidence about large models.

## Check yourself

1. In MLA, can different heads have different keys?

<details><summary>Answer</summary>

Yes. All heads read the same latent $c$, but each head has its own rows of $W_{UK}$, so $k^{(h)} = W_{UK}^{(h)} c$ differs per head. (In GQA, grouped heads have *identical* keys.)
</details>

2. Why is the position part of the key shared by all heads, and so small?

<details><summary>Answer</summary>

It must be cached too, so we keep it tiny (64 numbers, against 128 heads × 128 for a full key). One shared rotated key is enough to inject position, since the content part already differentiates heads.
</details>

<details><summary>Going deeper</summary>

- **Compute trade-off:** absorbed attention works in the latent dimension $r$ for every head, which costs more arithmetic per head than ordinary attention, but decoding is limited by memory *reads*, not arithmetic, so the smaller cache wins there. For the long prompt (prefill) the straightforward form is often preferred.
- DeepSeek also compresses the **queries** through a low-rank bottleneck (not for the cache, but to save activation memory in training).
- You can read it in real code: `DeepseekV3Attention` in [OpenModelLab](https://github.com/MINGYISU/OpenModelLab) (`kv_a_proj_with_mqa` is $W_{\text{down}}$ plus the shared rope key; `kv_b_proj` holds $W_{UK}$ and $W_{UV}$).
</details>

---
[Course map](../../README.md) · Prev: [A01 · Grouped-query attention (GQA)](01_grouped_query_attention.md) · Next: [A03 · Mixture of experts (MoE)](03_mixture_of_experts.md)
