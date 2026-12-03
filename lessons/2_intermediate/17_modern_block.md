# I17 · The modern block: MyGPT becomes LLaMA

**Track: 🟡 Intermediate**

> In one sentence: a modern LLM is our MyGPT with four swaps: **RMSNorm** for LayerNorm, **RoPE** for the position table, **SwiGLU** for the GELU feed-forward layer, and **no biases**,
> with the same pre-norm + residual skeleton.

## The idea

You now know all the parts. Here is the block from [I07](07_transformer_block.md) next to a LLaMA/Qwen-style block:

| | MyGPT block ([I07](07_transformer_block.md)) | modern block (LLaMA, Qwen) |
|---|---|---|
| normalisation | LayerNorm ($\gamma, \beta$) | RMSNorm ([I14](14_rmsnorm.md)) |
| positions | table added at the input ([B12](../1_basic/12_positional_embeddings.md)) | RoPE on queries and keys ([I15](15_rope.md)) |
| feed-forward | up, GELU, down, with biases ([I06](06_residual_and_feed_forward.md)) | SwiGLU, no biases ([I16](16_swiglu.md)) |
| attention | $H$ heads, each with its own K and V | same, or fewer K/V heads (grouped-query, [A01](../3_advanced/01_grouped_query_attention.md)) |
| skeleton | $x + \text{attn}(\text{norm}(x))$, then $x + \text{ffn}(\text{norm}(x))$ | **the same** |
| output | final norm, then $x\,E^\top$ (tied embeddings) | **the same** |

Everything else (embeddings, causal mask, next-token loss, generation) is unchanged. Mostly these swaps buy stability, speed and the ability to run longer texts at scale. They do **not**
change the idea.

## Code

`ModernBlock` in [`modules/modern.py`](../../modules/modern.py) and `ModernGPT` in [`models/modern/model.py`](../../models/modern/model.py):

```python
import torch
from modules.module import Module
from modules.modern import RMSNorm, SwiGLU, RoPEAttention

class MyModernBlock(Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads=None):
        self.norm1, self.norm2 = RMSNorm(embed_dim), RMSNorm(embed_dim)
        self.attn = RoPEAttention(embed_dim, num_heads, num_kv_heads)        # rotary positions inside
        self.ffn = SwiGLU(embed_dim, int(8 * embed_dim / 3))

    def _param_keys(self): return 'norm1', 'attn', 'norm2', 'ffn'
    def _config_keys(self): return self._param_keys()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
```

## Try it

```python
from models.example.model import MyGPT
from models.modern.model import ModernGPT

torch.manual_seed(0)
classic = MyGPT(max_seq_length=100, embed_dim=32, num_layers=2, num_heads=2)
modern = ModernGPT(max_seq_length=100, embed_dim=32, num_layers=2, num_heads=2)

ids, _ = modern.tokenizer.tokenize(['apple', 'fig'])
print(classic(ids).shape, modern(ids).shape)                       # same interface: [2, 6, 87]
print(sum(p.numel() for p in classic.parameters()), sum(p.numel() for p in modern.parameters()))   # 31456 vs 27456

block = MyModernBlock(embed_dim=16, num_heads=4, num_kv_heads=2)
print(block(torch.randn(2, 5, 16)).shape)                          # [2, 5, 16]: like every block
```

`ModernGPT` trains with the same `train` function, so we can race the two (`python -m models.modern.experiments`, 5 seeds, 300 steps):

| | loss at step 100 | loss at step 200 | final loss | parameters |
|---|---|---|---|---|
| classic: LayerNorm, position table, GELU | 1.35 | 0.26 | 0.19 | 31,200 |
| + RMSNorm | 1.38 | 0.26 | 0.19 | 31,040 |
| + RoPE | 1.45 | 0.28 | 0.19 | 28,000 |
| + SwiGLU | 1.34 | 0.24 | 0.18 | 30,816 |
| **modern: all three** | 1.50 | 0.25 | 0.19 | 27,456 |

On our toy task every combination ends at the same loss: this task is too small and easy for these changes to matter. We are not showing that the modern block is *better* here, but that
it is **a drop-in replacement that works** (fewer parameters, same quality). The reasons to prefer it, such as speed, stability when deep, longer context, show up at large scale.

**The answer key.** In `tests/test_modern.py`, our `ModernBlock` is loaded with the weights of Hugging Face's `LlamaDecoderLayer` and gives the same output to 4 decimal places, including grouped-query attention.
You have just written (a small version of) the exact layer used in LLaMA. Qwen2 is the same with biases on the query, key and value projections; Qwen3 adds an RMSNorm on each query and key.

## Check yourself

1. What stays the same between MyGPT and ModernGPT?

<details><summary>Answer</summary>

The skeleton (pre-norm, attention + feed-forward, both with residual connections), the causal mask, the tied output layer, the next-token loss and the generation loop. Only the insides of three parts changed.
</details>

2. Our `ModernGPT` has no `pos_embed`. How does it know where each token is?

<details><summary>Answer</summary>

Every attention layer rotates queries and keys by their position (RoPE), so position information enters the attention scores directly, in every layer.
</details>

<details><summary>Going deeper: read a real model</summary>

The OpenModelLab project ([github.com/MINGYISU/OpenModelLab](https://github.com/MINGYISU/OpenModelLab)) includes the real Qwen2, LLaMA and DeepSeek model files. Qwen2's `modeling_qwen2.py` reads top to bottom as exactly the pieces of this lesson:
`Qwen2RMSNorm`, `apply_rotary_pos_emb`, `Qwen2Attention`, `Qwen2MLP` (SwiGLU) and `Qwen2DecoderLayer`. Its model notes list the same table as above, and the family differences (Qwen3, DeepSeek).
</details>

---
[Course map](../../README.md) · Prev: [I16 · The gated feed-forward layer (SwiGLU)](16_swiglu.md) · Next: [I18 · Instruction tuning (SFT)](18_instruction_tuning.md)
