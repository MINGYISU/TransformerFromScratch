# B15 · The transformer block

**Track: 🟢 Basic**

> In one sentence: a transformer block lets every token **look at the others** (attention), then **think on its own**
> (a small neural network), and a GPT is just a stack of these blocks.

## The idea

You already know the first half: [attention](13_attention.md) lets a token collect information from the tokens before it.
A block adds three small helpers around it. Here they are in plain words:

| Part | What it does | Everyday picture |
|---|---|---|
| **Attention** | each token gathers information from earlier tokens | listening to the room |
| **Feed-forward network** | each token processes what it gathered, alone: a tiny [neural network](07_first_neural_network.md) (linear layer → [activation](06_activations.md) → linear layer) | thinking it over |
| **Residual connection** | *add* the result to the input instead of replacing it: $x + f(x)$ | adding a note to a page instead of rewriting it |
| **LayerNorm** | rescale each token's numbers so they never get too big or too small | keeping the volume steady |

One block is two steps, each one wrapped in the helpers:

```math
\begin{aligned}
x &\leftarrow x + \text{Attention}(\text{LayerNorm}(x)) && \text{talk to other tokens} \cr
x &\leftarrow x + \text{FeedForward}(\text{LayerNorm}(x)) && \text{think alone}
\end{aligned}
```

**Multi-head attention** is the same attention run a few times side by side ("heads"), so a token can look for different
things at once, like "the previous letter" and "the first letter". Its output is glued back to the same size.

The key fact: a block takes a table of vectors of shape `[B, T, E]` and gives back **the same shape**.
That is why we can stack as many blocks as we like. GPT-2 small stacks 12; our tiny model stacks 2.

## By hand

Take one token whose vector is $x = [1, 2]$. Say attention found a correction of $[0.5, -1]$.
The residual connection *adds* it: $[1, 2] + [0.5, -1] = [1.5, 1]$. If attention found nothing useful and
returned $[0, 0]$, the token would simply stay $[1, 2]$. A layer can never make things *worse than doing nothing*, which is why
deep stacks of blocks are trainable.

## Code

`TransformerBlock` in [`modules/module.py`](../../modules/module.py). Its whole forward pass is the two lines from above:

```python
import torch
from modules.module import TransformerBlock

block = TransformerBlock(embed_dim=8, num_heads=2)   # the same machinery as MyGPT uses

x = torch.randn(2, 5, 8)        # 2 texts, 5 tokens each, an 8-number vector per token
y = block(x)
print(x.shape, '->', y.shape)   # same shape out as in
```

## Try it

Stack the block twice. Nothing changes except the numbers:

```python
second = TransformerBlock(embed_dim=8, num_heads=2)
z = second(block(x))
print(z.shape)                                       # [2, 5, 8] again
print((y - x).abs().mean().item())                   # how much one block changed the tokens: a small correction
```

Because of the residual connection, the output stays close to the input: the block only adds a correction.

## Check yourself

1. Why does a block keep the shape `[B, T, E]`?

<details><summary>Answer</summary>

So the output of one block fits straight into the next. Attention and the feed-forward network both
return vectors of the same size, and the residual connection adds them to the input.
</details>

2. Which part moves information **between** tokens, and which part works on each token **alone**?

<details><summary>Answer</summary>

Attention moves information between tokens. The feed-forward network works on each token alone.
</details>

## Go further

🟡 These helpers each get their own lesson in the intermediate track, with the formulas and the code written out:
[multi-head attention (I04)](../2_intermediate/04_multi_head_attention.md) ·
[LayerNorm (I05)](../2_intermediate/05_layer_norm.md) ·
[residuals and the feed-forward network (I06)](../2_intermediate/06_residual_and_feed_forward.md) ·
[the block, line by line (I07)](../2_intermediate/07_transformer_block.md).

---
[Course map](../../README.md) · Prev: [B14 · Masks](14_masks.md) · Next: [B16 · Assembling GPT](16_assemble_gpt.md)
