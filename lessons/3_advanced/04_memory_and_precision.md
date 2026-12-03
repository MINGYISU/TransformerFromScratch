# A04 · Memory and numerical precision

**Track: 🔴 Advanced**

> In one sentence: training a model needs about **16 bytes per parameter** (weights, gradients, a high-precision master copy, and Adam's two statistics) plus the **activations** kept for the backward pass, and the tools to fit it
> are lower-precision numbers (bf16), keeping a 32-bit master copy, **gradient checkpointing**, and training fewer parameters (LoRA).

## Before we start: a quick recap

- **Adam** ([I02](../2_intermediate/02_momentum_and_adam.md)) keeps two extra numbers per parameter: the running average of gradients $m$ and of squared gradients $v$.
- **Backward** ([B02](../1_basic/02_gradients.md)) needs the *intermediate values* of the forward pass (to compute slopes), so the forward pass must store them: these are the **activations**.
- **Gradient accumulation** ([I19](../2_intermediate/19_packing_and_batches.md)) cuts activation memory by running micro-batches; **LoRA** ([I20](../2_intermediate/20_lora.md)) removes gradients and Adam states for frozen weights; the **KV cache** ([I13](../2_intermediate/13_kv_cache.md)) is the memory cost at inference.

## The idea

GPU memory is the hard limit of modern training. Four things fill it:

1. **Weights**: $P$ numbers.
2. **Gradients**: another $P$ numbers (one slope per weight).
3. **Optimizer state**: Adam stores $m$ and $v$, two more $P$.
4. **Activations**: everything the forward pass saves for backward. It grows with batch size, text length and depth.

**Number formats.** A floating-point number is stored as sign, exponent (its *range*) and mantissa (its *precision*):

| format | bits | exponent | mantissa | largest value | smallest relative step |
|---|---|---|---|---|---|
| fp32 | 32 | 8 | 23 | $3 \times 10^{38}$ | $1.2 \times 10^{-7}$ |
| fp16 | 16 | 5 | 10 | **65,504** | $1 \times 10^{-3}$ |
| **bf16** | 16 | 8 | 7 | $3 \times 10^{38}$ | $8 \times 10^{-3}$ |

bf16 ("brain float") has the same *range* as fp32 but less precision. fp16 has more precision but a tiny range, so large activations overflow to infinity (and small gradients underflow to 0, which needs "loss scaling" to work around).
Almost all LLM training uses bf16.

**Why a 32-bit master copy.** A training step changes a weight by a *tiny* amount, such as $10^{-3}$ relative. In bf16, adding $0.001$ to $1.0$ rounds back to $1.0$: **the update vanishes**. So the optimizer keeps its own fp32 copy of the weights, applies the update there, and hands a bf16 copy to the forward and backward passes. This is **mixed precision**.

Putting it together, per parameter: 2 (bf16 weight) + 2 (bf16 gradient) + 4 (fp32 master) + 4 ($m$) + 4 ($v$) = **16 bytes**.

**Activation checkpointing** (gradient checkpointing). Instead of saving every intermediate value, save only the input of each block. During backward, re-run the block's forward to rebuild what is needed. You trade about one extra forward pass (around +33% compute) for activation memory that no longer grows with depth in the same way.

## By hand

A 7-billion-parameter model, in GB ($10^9$ bytes):

| | weights | gradients | master fp32 | Adam $m, v$ | total |
|---|---|---|---|---|---|
| inference (bf16) | 14 | | | | **14** |
| full fine-tuning | 14 | 14 | 28 | 56 | **112** |

112 GB, before activations: it does not fit on one 80 GB GPU. That is why training is spread across many GPUs ([A05](05_distributed_training.md)), and why LoRA is popular: with 40 million trainable parameters, only those need gradients and Adam states, so the total is about **14.6 GB**.

## Code

[`modules/memory.py`](../../modules/memory.py): the arithmetic, and a way to measure activations by listening to what PyTorch saves for backward:

```python
import torch

def training_memory_bytes(n_params, trainable_params=None, weight_bytes=2, grad_bytes=2, master_weights=True, adam=True):
    trainable_params = n_params if trainable_params is None else trainable_params      # frozen weights need only their weights
    return {'weights': n_params * weight_bytes,
            'gradients': trainable_params * grad_bytes,
            'master weights': trainable_params * 4 if master_weights else 0,
            'adam m and v': trainable_params * 8 if adam else 0}

def saved_activation_bytes(forward_fn):
    seen = {}
    def pack(tensor):                                    # called for every tensor kept for backward
        seen[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = forward_fn()
    return sum(seen.values()), result
```

## Try it

The arithmetic for the 7B model, and for LoRA:

```python
GB = 1e9
full = training_memory_bytes(7e9)
print({name: value / GB for name, value in full.items()}, sum(full.values()) / GB, 'GB')       # 14, 14, 28, 56 = 112
lora = training_memory_bytes(7e9, trainable_params=40e6)
print(sum(lora.values()) / GB, 'GB with LoRA')                                                   # about 14.6
```

Why a master copy matters, and why bf16 has a bigger range than fp16:

```python
w16, w32 = torch.tensor(1.0, dtype=torch.bfloat16), torch.tensor(1.0)
for _ in range(100):                                      # 100 updates of -0.001
    w16 = w16 - torch.tensor(0.001, dtype=torch.bfloat16)
    w32 = w32 - 0.001
print(w16.item(), w32.item())                             # 1.0 (nothing moved!) against 0.9
print(torch.tensor(70000.).half().item(), torch.tensor(70000.).bfloat16().item())     # inf against 70144
```

Now measure the activations of our own model, and see what checkpointing saves. We run the same loss on 4 blocks, normally and with each block checkpointed:

```python
import warnings
from torch.utils.checkpoint import checkpoint
from models.example.model import MyGPT

warnings.filterwarnings('ignore', category=FutureWarning)
torch.manual_seed(0)
model = MyGPT(max_seq_length=100, embed_dim=64, num_layers=4, num_heads=4)
print(sum(p.numel() for p in model.parameters()), 'parameters,', 16 * sum(p.numel() for p in model.parameters()) / 1e6, 'MB at 16 bytes each')

def run(ids, use_checkpoint):
    x = model.encode(ids)
    for block in model.blocks.modules:
        x = checkpoint(block, x, use_reentrant=False) if use_checkpoint else block(x)   # recompute inside backward
    return (model.ln_f(x) @ model.token_embed.t()).sum()

for batch in (4, 16, 64):
    ids, _ = model.tokenizer.tokenize(['banana'] * batch)
    normal, loss1 = saved_activation_bytes(lambda: run(ids, False))
    saved, loss2 = saved_activation_bytes(lambda: run(ids, True))
    print(f'batch {batch:2d}: {normal / 1e6:5.1f} MB saved normally, {saved / 1e6:5.2f} MB with checkpointing')

# the gradients are exactly the same: checkpointing changes the memory, not the maths
ids, _ = model.tokenizer.tokenize(['banana'] * 8)
grads = []
for use_checkpoint in (False, True):
    for p in model.parameters():
        p.grad = None
    run(ids, use_checkpoint).backward()
    grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
print((grads[0] - grads[1]).abs().max().item())            # 0.0
```

Typical output: activation memory grows **with the batch** (1.7 MB, 4.3 MB, 14.6 MB; the weights themselves are part of what is saved), while checkpointing keeps roughly one input per block (0.08, 0.25, 0.95 MB): about 15× less here.

## Check yourself

1. You double the sequence length. What happens to activation memory, and to the KV cache?

<details><summary>Answer</summary>

Both roughly double, since they grow with the number of tokens. (Without special kernels, the attention score matrix grows with the *square*: $T \times T$ per head, which is why efficient attention kernels such as FlashAttention matter for long texts.)
</details>

2. Why does LoRA save so much memory even though the full model still sits in memory?

<details><summary>Answer</summary>

Gradients, master weights and Adam's $m, v$ ($14$ of the 16 bytes per parameter) exist only for *trained* parameters. The frozen base needs just its 2-byte weights. Activations are still needed, since the backward pass flows through the frozen layers to reach the adapters.
</details>

<details><summary>Going deeper</summary>

- **fp8 and lower:** the newest training runs use 8-bit formats for the matrix multiplications, with per-block scaling factors, keeping accumulations in higher precision.
- **8-bit optimizers and 4-bit weights** (QLoRA) shrink the other terms of the budget.
- **Reading a real recipe:** in [OpenModelLab](https://github.com/MINGYISU/OpenModelLab), full fine-tuning loads fp32 master weights and runs bf16 autocast, while LoRA keeps the frozen base in bf16, the same trade-offs as above (see its `02_training_setup` note).
</details>

---
[Course map](../../README.md) · Prev: [A03 · Mixture of experts (MoE)](03_mixture_of_experts.md) · Next: [A05 · Distributed training: DDP, ZeRO and FSDP](05_distributed_training.md)
