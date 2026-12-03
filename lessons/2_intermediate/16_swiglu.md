# I16 · The gated feed-forward layer (SwiGLU)

**Track: 🟡 Intermediate**

> In one sentence: instead of one hidden layer with an activation, SwiGLU makes **two** hidden vectors from the token, passes one through a smooth
> activation to act as a **gate**, and multiplies the two: $\text{down}(\text{silu}(\text{gate}(x)) \cdot \text{up}(x))$.

## The idea

The feed-forward network ([I06](06_residual_and_feed_forward.md)) is: widen by 4×, apply GELU, shrink back. Shazeer (2020) tried **gated linear units (GLU)**:
compute two different projections of the token, and let one of them decide, feature by feature, how much of the other passes.

```math
\text{FFN}_{\text{classic}}(x) = W_{\text{down}}\, \text{GELU}(W_{\text{up}} x)
\qquad
\text{SwiGLU}(x) = W_{\text{down}}\,\big(\text{silu}(W_{\text{gate}}\, x) \odot (W_{\text{up}}\, x)\big)
```

where $\text{silu}(z) = z \cdot \sigma(z)$ is a smooth ReLU-like curve ("swish"), and $\odot$ means multiply element by element.
The gate is a soft switch: near 0 the feature is blocked, large and positive it lets the feature through. Multiplying gives the layer richer interactions than a plain activation can.
In many experiments gated layers train a little better at the same size. LLaMA, Qwen, DeepSeek and others use SwiGLU, and drop all bias terms.

**Keeping the size fair.** The classic layer has 2 matrices of size $E \times 4E$, so $8E^2$ numbers. SwiGLU has 3 matrices ($E \times h$), so to match we choose
$h = \frac{8}{3}E$: $3 \cdot E \cdot \frac{8}{3}E = 8E^2$.

## By hand

One token, two features: $\text{gate}(x) = [2, -2]$, $\text{up}(x) = [10, 10]$. Then $\text{silu}(2) = 2 \cdot 0.88 = 1.76$ and $\text{silu}(-2) = -2 \cdot 0.12 = -0.24$:

$$\text{silu}(\text{gate}) \odot \text{up} = [1.76 \cdot 10,\ -0.24 \cdot 10] = [17.6,\ -2.4]$$

The feature with the open gate passes strongly, and the one with the closed gate is nearly blocked, though both had the same value in `up`.

## Code

`swiglu` in [`modules/function.py`](../../modules/function.py), and `SwiGLU` in [`modules/modern.py`](../../modules/modern.py):

```python
import torch
from modules.function import linear

def silu(x):
    return x * torch.sigmoid(x)

def swiglu(x, W_gate, W_up, W_down):                       # weights are [out, in]; no biases
    return linear(silu(linear(x, W_gate)) * linear(x, W_up), W_down)
```

## Try it

```python
print(silu(torch.tensor([2.0, -2.0, 0.0])))              # [1.76, -0.24, 0.0]

E = 32
h = int(8 * E / 3)                                       # 85
classic = 2 * E * (4 * E)                                # two matrices
gated = 3 * E * h                                        # three matrices
print(classic, gated)                                    # 8192 vs 8160: about the same size

# closing the gate switches the whole layer off, whatever `up` says
x = torch.randn(1, 3, E)
W_up, W_down = torch.randn(h, E), torch.randn(E, h)
W_gate_closed = torch.zeros(h, E)                        # gate(x) = 0, silu(0) = 0
print(swiglu(x, W_gate_closed, W_up, W_down).abs().max())           # 0
```

In the GPT (5 seeds, 300 steps): classic GELU feed-forward ends with loss 0.19, SwiGLU 0.18. They are about equal here. The gain is small and shows at scale.

## Check yourself

1. Why `silu` and not a plain sigmoid for the gate?

<details><summary>Answer</summary>

In SwiGLU the sigmoid is hidden *inside* silu: $\text{silu}(z) = z\,\sigma(z)$ is smooth, lets negative values through a little, and has a useful slope everywhere. A "GLU" originally used $\sigma$ directly; swapping in other activations (GELU gives "GeGLU") works about equally well.
</details>

2. What happens to the parameter count if we keep the hidden size $4E$ with three matrices?

<details><summary>Answer</summary>

$3 \cdot E \cdot 4E = 12E^2$ instead of $8E^2$: 50% more parameters in every feed-forward layer. That is why the hidden size is reduced to $\frac{8}{3}E$.
</details>

<details><summary>Going deeper: why do gates help?</summary>

Nobody has a complete theory; the original paper credits "divine benevolence". A useful intuition: a product of two projections is a **second-order** feature, so the layer can compute things like "feature A *and* feature B", which a single activation after one projection can only imitate with more width.
</details>

---
[Course map](../../README.md) · Prev: [I15 · Rotary position embeddings (RoPE)](15_rope.md) · Next: [I17 · The modern block: MyGPT becomes LLaMA](17_modern_block.md)
