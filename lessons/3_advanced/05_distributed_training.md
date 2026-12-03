# A05 · Distributed training: DDP, ZeRO and FSDP

**Track: 🔴 Advanced**

> In one sentence: to train on many GPUs, either give every GPU a **slice of the batch** and add up their gradients (data parallelism, an *all-reduce*), or also **split the training state** (weights, gradients, Adam statistics) among the GPUs
> so that no GPU holds a full copy (ZeRO and FSDP).

## Before we start: a quick recap

- **Gradient accumulation** ([I19](../2_intermediate/19_packing_and_batches.md)): gradients of micro-batches **add up**, and dividing by the *total token count* gives exactly the big-batch gradient.
- **16 bytes per parameter** ([A04](04_memory_and_precision.md)): a 7B model needs 112 GB of training state, more than one 80 GB GPU holds.
- **Experts** ([A03](03_mixture_of_experts.md)) can live on different devices.

## The idea

**Data parallelism (DDP).** Every GPU holds a full copy of the model, and each processes a different slice of the batch. After the backward pass each has a gradient for *its* slice. The whole batch's gradient is their **sum**
(exactly the accumulation rule of I19, only with the micro-batches running at the same time), so the GPUs run an **all-reduce**: afterwards everyone holds the sum, takes the same optimizer step, and stays in sync.
The all-reduce is done in a *ring*: GPUs pass chunks to their neighbour, and each GPU sends and receives only $2\,\frac{N-1}{N}$ times the gradient size, almost independent of $N$.

**The memory problem.** DDP replicates everything: 16 bytes per parameter on *every* GPU. **ZeRO** (Rajbhandari et al., 2020) notices that this is wasteful and removes the replicas in three stages:

| stage | what is split among the $N$ GPUs | memory per parameter |
|---|---|---|
| DDP | nothing | 16 |
| ZeRO-1 | optimizer state (12 bytes) | $4 + 12/N$ |
| ZeRO-2 | + gradients | $2 + 14/N$ |
| ZeRO-3 = **FSDP** | + the weights themselves | $16/N$ |

At stage 3 each GPU keeps only **its slice** of every weight matrix. Before a layer runs, the GPUs **all-gather** that layer's weights (everyone briefly has the full layer), compute, then free the other slices; in backward
the gradients are **reduce-scattered**, so each GPU receives only the summed gradient of *its* slice, and updates only *its* slice of the optimizer state. More communication, much less memory.

Other ways to split a model, usually combined with the above in the biggest runs:

| name | what is split | communication |
|---|---|---|
| tensor parallelism | each weight matrix, across GPUs inside one machine | all-reduce in every layer (needs fast links) |
| pipeline parallelism | the layers: GPU 1 has layers 1-8, GPU 2 has 9-16, ... | activations between stages |
| expert parallelism | the experts of a mixture of experts | all-to-all of tokens ([A03](03_mixture_of_experts.md)) |

## By hand

A 7B model on 8 GPUs, from the table (GB per GPU): DDP $16 \times 7 = 112$; ZeRO-1 $(4 + 12/8) \times 7 = 38.5$; ZeRO-2 $(2 + 14/8) \times 7 = 26.25$; ZeRO-3 $16/8 \times 7 = 14$.
Only the last two fit an 80 GB GPU comfortably once activations are added.

Ring all-reduce with $N = 4$ GPUs and a gradient of 12 numbers: split it in 4 chunks of 3. Phase 1 (reduce-scatter) takes 3 steps in which each GPU sends one chunk (3 numbers); phase 2 (all-gather) takes 3 more.
Each GPU sends $6 \times 3 = 18$ numbers $= 2 \cdot \frac{3}{4} \cdot 12$. With $N = 1000$ it would send $\approx 2 \times 12$: the cost per GPU hardly grows.

## Code

[`modules/parallel_sim.py`](../../modules/parallel_sim.py) simulates all of this on one machine, so every step can be inspected. "Workers" are list entries, "communication" is arithmetic:

```python
import torch

def ring_all_reduce(tensors):                                  # one tensor per worker -> everyone gets the SUM
    n = len(tensors)
    chunks = [list(t.chunk(n)) for t in tensors]               # chunks[worker][i]
    sent = 0
    for step in range(n - 1):                                  # phase 1, reduce-scatter
        for worker in range(n):
            i = (worker - step) % n                            # the chunk passed to the right neighbour
            chunks[(worker + 1) % n][i] = chunks[(worker + 1) % n][i] + chunks[worker][i]
        sent += len(chunks[0][0])
    for step in range(n - 1):                                  # phase 2, all-gather
        for worker in range(n):
            i = (worker + 1 - step) % n
            chunks[(worker + 1) % n][i] = chunks[worker][i].clone()
        sent += len(chunks[0][0])
    return [torch.cat(c) for c in chunks], sent
```

And the real thing: [`models/example/ddp_demo.py`](../../models/example/ddp_demo.py) starts **two processes** on your CPU with `torch.multiprocessing`, makes each one train on half of the batch, and calls
`torch.distributed.all_reduce` (the CPU backend is called `gloo`; on GPUs it is NCCL). Run it with `python -m models.example.ddp_demo`.

## Try it

```python
import random
from models.example.model import MyGPT
from models.example.train import FRUITS
from models.example.packing import gradient_of
from modules.parallel_sim import data_parallel_gradients, memory_per_gpu_gb, shard, all_gather

torch.manual_seed(0); random.seed(0)
model = MyGPT(max_seq_length=50, embed_dim=16, num_layers=1, num_heads=2)
ids, _ = model.tokenizer.tokenize(random.choices(FRUITS, k=8))
x, y = ids[:, :-1], ids[:, 1:]

per_worker = data_parallel_gradients(model, x, y, n_workers=4)       # each "GPU" sees 2 of the 8 words
reduced, sent = ring_all_reduce(per_worker)
whole_batch = gradient_of(model, [(x, y)])                           # one GPU, all 8 words
print((reduced[0] - whole_batch).abs().max().item())                 # about 1e-7: data parallel = the big batch
print(all(torch.allclose(r, reduced[0]) for r in reduced))           # True: every worker holds the same sum
print(sent, 'numbers sent per worker; the gradient has', len(whole_batch))   # about 2 * (3/4) * size

for stage in range(4):
    print(f'ZeRO stage {stage}: {memory_per_gpu_gb(7e9, 8, stage):6.2f} GB per GPU for a 7B model on 8 GPUs')

w = model.blocks.modules[0].mlp.fc1.W.data                           # FSDP in miniature: shard a weight, gather it when needed
pieces = shard(w, 4)
print([p.numel() for p in pieces], torch.equal(all_gather(pieces, w.shape), w))
```

## Check yourself

1. In DDP, why must all GPUs start from the same weights and use the same optimizer step?

<details><summary>Answer</summary>

After the all-reduce each GPU has the same gradient, so the same step on the same weights keeps them identical. If the starting weights differed (or the data order of random numbers like dropout got out of sync), the copies would drift apart and "one model" would silently become several. That is why runs seed the model identically on every GPU.
</details>

2. ZeRO-3 communicates more than DDP. Why use it?

<details><summary>Answer</summary>

It makes models fit that cannot otherwise be trained at all: 16 bytes per parameter becomes $16/N$. The extra traffic (an all-gather of every layer in forward and in backward, plus a reduce-scatter) can partly be hidden by overlapping it with computation.
</details>

<details><summary>Going deeper</summary>

- **Sanity check used in practice:** the same configuration on 1 GPU and on $N$ GPUs, at the same *global* batch, should give almost identical loss curves. The `ddp_demo` above is that test in miniature.
- **Gradient accumulation with DDP:** skip the all-reduce on all but the last micro-batch (`model.no_sync()` in PyTorch), or you pay the communication every time.
- **Real configuration:** [OpenModelLab](https://github.com/MINGYISU/OpenModelLab) documents DDP, FSDP2 and ZeRO-2/3 launches (`torchrun --nproc_per_node N`) in its `03_distributed` note.
</details>

---
[Course map](../../README.md) · Prev: [A04 · Memory and numerical precision](04_memory_and_precision.md) · Next: [A06 · GradCache: big contrastive batches in small memory](06_gradcache.md)
