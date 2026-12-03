# I15 · Rotary position embeddings (RoPE)

**Track: 🟡 Intermediate**

> In one sentence: instead of *adding* a position vector to each token, RoPE **rotates** every query and key by an angle that
> grows with the token's position, so the attention score between two tokens depends only on **how far apart** they are.

## The idea

Our position table ([B12](../1_basic/12_positional_embeddings.md)) has one learned vector per position, added to the token embedding at the input. Two weaknesses:

- It knows **absolute** places ("this is token 7"), but language mostly cares about **relative** ones ("the word right before me").
- It has no row for position 101 if it was built for 100. The model cannot go longer.

RoPE (Su et al., 2021) injects position *inside attention*. Attention is a dot product $q \cdot k$ between a query and a key. A dot product
only depends on the **angle** between two vectors, and rotating both vectors by the same angle doesn't change it. So:

1. Treat each query/key as pairs of numbers, which are points in a 2-D plane.
2. Rotate the pair at position $m$ by the angle $m\theta$.
3. Compute attention as usual.

Rotating the query at position $m$ by $m\theta$ and the key at position $n$ by $n\theta$ leaves an angle difference of $(m - n)\theta$. The score therefore depends on the
**relative distance $m - n$** and on the content, and on nothing else.

Different pairs turn at different speeds: $\theta_i = 10000^{-2i/d}$. Pair 0 turns fast (it can tell neighbours apart), the last pairs turn very slowly (they separate far-apart tokens), like the hands of a clock.

## By hand

One pair, $q = k = (1, 0)$, rotation speed $\theta = 1$ radian per position. After rotating, the score is
$q_m \cdot k_n = \cos((m - n) \cdot 1)$:

| query at $m$ | key at $n$ | distance | score |
|---|---|---|---|
| 3 | 1 | 2 | $\cos 2 = -0.42$ |
| 10 | 8 | 2 | $\cos 2 = -0.42$ |
| 5 | 5 | 0 | $\cos 0 = 1$ |

Rows 1 and 2 have the same score although the tokens sit in different places. That is relative position.

## Code

`rope_cos_sin` and `apply_rope` in [`modules/function.py`](../../modules/function.py). We rotate the pair $(x_i,\ x_{i+d/2})$, using the layout LLaMA uses:

```python
import torch

def rope_cos_sin(positions, head_dim, base=10000.0):
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)     # one speed per pair
    angles = positions.float()[:, None] * freqs[None, :]                   # [T, head_dim/2]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()

def rotate_half(x):                                                        # (x1, x2) -> (-x2, x1)
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

def apply_rope(x, cos, sin):                                               # a 2-D rotation, for every pair at once
    return x * cos + rotate_half(x) * sin
```

In `RoPEAttention` ([`modules/modern.py`](../../modules/modern.py)) it is applied to the queries and keys, **never** to the values, right before the dot product.
The model has no position table at all.

## Try it

```python
q, k = torch.randn(8), torch.randn(8)                   # one query and one key vector, head size 8
cos, sin = rope_cos_sin(torch.arange(30), head_dim=8)

def score(m, n):                                        # query placed at position m, key at position n
    return (apply_rope(q[None], cos[m:m+1], sin[m:m+1]) * apply_rope(k[None], cos[n:n+1], sin[n:n+1])).sum().item()

print(score(3, 1), score(20, 18))                       # same distance (2): same score
print(score(3, 1), score(3, 2))                         # different distance: different score
print(rope_cos_sin(torch.arange(1), 8)[0][0])           # position 0: cos = 1, no rotation at all
```

How fast does each pair turn?

```python
speeds = 10000.0 ** (-torch.arange(0, 8, 2).float() / 8)
print(speeds)             # [1.0, 0.1, 0.01, 0.001] radians per position: from fast to slow
```

Rotating also keeps each vector's **length** unchanged, so it changes *where* a vector points but never how strong it is.

Result in the GPT (5 seeds, 300 steps, loss at step 100, 200, final): a position table gives 1.35 / 0.26 / 0.19, RoPE gives 1.45 / 0.28 / 0.19. It learns about as well, with $T \times E$ fewer parameters, and no maximum length.

## Check yourself

1. Why rotate queries and keys but not values?

<details><summary>Answer</summary>

Position should change *who attends to whom*, which is decided by the $q \cdot k$ scores. Values carry the content that gets copied; if we rotated them, the output would depend on absolute positions again.
</details>

2. In the table, the scores in rows 1 and 2 are equal. Would they still be equal if the token *contents* ($q$ and $k$) differed between the rows?

<details><summary>Answer</summary>

No. The score has two ingredients: the content ($q$ and $k$) and the relative distance. RoPE only promises that, for the same content, the score depends on the distance alone.
</details>

<details><summary>Going deeper: longer than training</summary>

RoPE does not strictly forbid longer texts, but a model trained on 4,000 tokens has never seen the slow pairs at large angles, and degrades. Fixes such as *position interpolation*, NTK-aware scaling and YaRN
squeeze the angles (or change the base 10000) so that a longer text looks like a training-length one, usually with a short fine-tune. This is how many models went from 4k to 128k+ of context.
</details>

---
[Course map](../../README.md) · Prev: [I14 · RMSNorm](14_rmsnorm.md) · Next: [I16 · The gated feed-forward layer (SwiGLU)](16_swiglu.md)
