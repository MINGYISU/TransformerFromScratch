# I14 · RMSNorm

**Track: 🟡 Intermediate**

> In one sentence: RMSNorm keeps each token's numbers in a healthy range by dividing them by their root-mean-square, skipping
> LayerNorm's mean subtraction and bias, so it is simpler, cheaper, and works just as well.

## The idea

[LayerNorm](05_layer_norm.md) does three things to each token's vector $x$ of $E$ numbers: subtract the mean, divide by the standard deviation, then scale by $\gamma$ and shift by $\beta$.
Zhang & Sennrich (2019) asked which of these actually matters, and found that **re-scaling** does the work, while **re-centring** can be dropped:

```math
\text{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\frac{1}{E}\sum_i x_i^2 + \epsilon}}
```

The denominator is the **root mean square** (RMS) of the vector. There is no mean to subtract, and only one learned vector $g$ (no $\beta$).
LLaMA, Qwen, DeepSeek and almost every modern LLM use it.

| | LayerNorm | RMSNorm |
|---|---|---|
| subtract the mean | yes | no |
| divide by | standard deviation | root mean square |
| learned numbers | $\gamma, \beta$ ($2E$) | $g$ ($E$) |

## By hand

Take $x = [3, 4]$ (and ignore $\epsilon$):

- **LayerNorm:** mean $3.5$, standard deviation $0.5$ gives $[-1, +1]$.
- **RMSNorm:** $\text{rms} = \sqrt{(9 + 16)/2} = 3.54$ gives $[0.85,\ 1.13]$.

LayerNorm always outputs mean 0 and spread 1. RMSNorm only promises that the *mean of the squares is 1*: the vector keeps its direction, it is just rescaled. Note that RMSNorm never changes *which* feature is biggest.

## Code

`rms_norm` in [`modules/function.py`](../../modules/function.py), and the `RMSNorm` module in [`modules/modern.py`](../../modules/modern.py):

```python
import torch

def rms_norm(x, weight, eps=1e-6):
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)   # 1 / root-mean-square
    return weight * x * rms
```

## Try it

```python
from modules.function import layer_norm

x = torch.tensor([[3.0, 4.0]])
print(layer_norm(x, torch.ones(2), torch.zeros(2), eps=0.0))        # [-1, 1]
print(rms_norm(x, torch.ones(2), eps=0.0))                          # [0.85, 1.13]

# our function against PyTorch's own RMSNorm
x = torch.randn(2, 5, 16) * 10 + 3                                  # big numbers, not centred
reference = torch.nn.RMSNorm(16, eps=1e-6)
print(torch.allclose(rms_norm(x, torch.ones(16)), reference(x), atol=1e-5))     # True
print(rms_norm(x, torch.ones(16)).pow(2).mean(dim=-1)[0])           # about 1 for every token
```

Swapping it into the GPT. We trained five small GPTs for 300 steps, average of 5 seeds (`python -m models.modern.experiments`):

| | loss at step 100 | loss at step 200 | final loss | parameters |
|---|---|---|---|---|
| LayerNorm | 1.35 | 0.26 | 0.19 | 31,200 |
| **RMSNorm** | 1.38 | 0.26 | 0.19 | 31,040 |

The same quality, with fewer parameters and fewer operations. (At this tiny scale, all the modern pieces train alike. Their payoff shows up at large scale and long training.)

## Check yourself

1. Why can RMSNorm skip the mean?

<details><summary>Answer</summary>

The next layer can absorb a constant shift by itself (it has its own weights and biases), so re-centring adds little. What matters for stability is keeping the *size* of the vectors under control.
</details>

2. What does RMSNorm do to the vector $[0, 0, 0, 0]$?

<details><summary>Answer</summary>

$\epsilon$ saves us: the denominator is $\sqrt{\epsilon}$, not 0, and the output is still $[0,0,0,0]$.
</details>

<details><summary>Going deeper: where norms live</summary>

- Modern models normalise **before** each sub-layer (pre-norm, [I07](07_transformer_block.md)) plus once at the end. Qwen3 also applies an RMSNorm to every query and key vector before attention, which keeps attention scores from growing too large.
- Libraries often compute the norm in 32-bit floats even when the model runs in 16-bit, because squaring small 16-bit numbers loses precision.
</details>

---
[Course map](../../README.md) · Prev: [I13 · The KV cache](13_kv_cache.md) · Next: [I15 · Rotary position embeddings (RoPE)](15_rope.md)
