# A06 · GradCache: big contrastive batches in small memory

**Track: 🔴 Advanced**

> In one sentence: contrastive learning wants a huge batch, but memory allows only a small one. **GradCache** gets the exact gradient of the huge batch by (1) embedding everything *without* keeping activations,
> (2) computing the loss and the gradient *with respect to the embeddings only*, then (3) re-running the model chunk by chunk and feeding in those cached gradients.

## Before we start: a quick recap

- **InfoNCE** ([I22](../2_intermediate/22_contrastive_learning.md)): every other example in the batch is a negative, so a bigger batch means more and harder negatives. Our table: batch 2 gave 72% recall, batch 14 gave 96%.
- **Gradient accumulation** ([I19](../2_intermediate/19_packing_and_batches.md)): for a loss that is a sum over examples, you can split the batch, add up the gradients, and get the big-batch gradient. **That fails here**, see below.
- **Activation memory and checkpointing** ([A04](04_memory_and_precision.md)): backward needs the activations of the forward pass; checkpointing drops them and recomputes them later. GradCache uses the same trade: more compute for less memory.

## The idea

**Why accumulation does not work.** In next-token training the loss of a batch is the sum of the losses of its tokens, so you can cut the batch in pieces. InfoNCE is different: the loss of query $i$ needs the embeddings of **all** $B$ positives
(they are its negatives). Split a batch of 14 into 7 batches of 2, average the 7 losses, and each query sees only 1 negative instead of 13. That is just training with batch size 2.

**The key observation.** Write the loss as a function of the embeddings $\mathcal{L}(r_1, \dots, r_{2B})$, where $r_k = f_\theta(x_k)$. By the chain rule

```math
\frac{\partial \mathcal{L}}{\partial \theta} = \sum_{k} \frac{\partial \mathcal{L}}{\partial r_k} \cdot \frac{\partial r_k}{\partial \theta}
```

The first factor, $g_k = \partial \mathcal{L} / \partial r_k$, is a vector of size $E$ per example. It depends on the other examples, but it needs **only the embeddings**, not the activations inside the model.
The second factor depends on example $k$ alone. So the two can be computed at different times:

1. **Forward, no graph.** Embed all $2B$ texts in chunks under `torch.no_grad()`. Nothing is kept except the $2B$ embeddings (tiny: $2B \times E$ numbers).
2. **Loss and cached gradient.** Compute the InfoNCE loss on the embeddings, call `backward()`: PyTorch fills in $g_k$ for each embedding and touches no weight. This is the **gradient cache**.
3. **Forward again with a graph, chunk by chunk.** For a chunk, recompute its embeddings (this time keeping activations) and call `embeddings.backward(g)` with the cached $g$. The weight gradients of the chunk are added into `.grad`. Free the chunk, take the next.

The result is *exactly* the full-batch gradient. The price is one extra forward pass (about +30% compute, the same bargain as gradient checkpointing). The peak activation memory is that of one chunk, no matter how large the batch is.
Only the $B \times B$ similarity matrix and the $2B$ embeddings stay, which is tiny compared with activations.

## By hand

Take two queries and two positives with 1-dimensional embeddings (made-up numbers), $q = [0.6, 0.2]$ and $p = [0.5, 0.1]$, $\tau = 1$. The similarity table is $q_i p_j$:
$\begin{pmatrix} 0.30 & 0.06 \\ 0.10 & 0.02 \end{pmatrix}$. The loss of row 1 is $-\log \dfrac{e^{0.30}}{e^{0.30} + e^{0.06}}$, so it depends on $p_2$ too.
Its derivative with respect to $q_1$ is $(s_1 p_1 + s_2 p_2) - p_1$, where $s_j$ is the softmax probability of column $j$. It contains $p_2$: the gradient of an embedding mixes in the embeddings of its negatives. That is what the cache stores, and why one chunk alone cannot compute it.

## Code

[`models/example/gradcache.py`](../../models/example/gradcache.py). First the ordinary step, for comparison:

```python
import torch
from models.example.embedder import embed, info_nce
from models.example.gradcache import clear_gradients

def full_batch_step(model, queries, positives, temperature=0.05, pooling='last'):
    clear_gradients(model)
    loss = info_nce(embed(model, queries, pooling), embed(model, positives, pooling), temperature)
    loss.backward()                  # every activation of the whole batch is alive until here
    return loss.item()
```

And GradCache, the three steps of the idea:

```python
def grad_cache_step(model, queries, positives, chunk_size=2, temperature=0.05, pooling='last'):
    def chunks(texts):
        return [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]

    clear_gradients(model)
    with torch.no_grad():                                                   # 1. forward without a graph
        q = torch.cat([embed(model, c, pooling) for c in chunks(queries)])
        p = torch.cat([embed(model, c, pooling) for c in chunks(positives)])
    q.requires_grad_(); p.requires_grad_()
    loss = info_nce(q, p, temperature)                                      # 2. the loss on embeddings alone
    loss.backward()                                                         #    -> q.grad, p.grad: the cache

    for texts, reps in ((queries, q), (positives, p)):                      # 3. forward again, chunk by chunk
        for i, c in enumerate(chunks(texts)):
            out = embed(model, c, pooling)                                  #    with activations, for this chunk only
            out.backward(reps.grad[i * chunk_size: i * chunk_size + len(c)])   # the chain rule: cached gradient x d embedding / d weights
    return loss.item()
```

Note `out.backward(grad)`: when the output is not a single number, PyTorch wants "the gradient of the loss with respect to this output" and multiplies it with the local derivatives. The cache *is* that gradient.

## Try it

The gradients are the same (up to float rounding), the activation memory is not.

```python
import random
from models.example.train import train
from models.example.embedder import make_typo, TRAIN_WORDS
from models.example.gradcache import grad_cache_step, peak_activation_bytes

torch.manual_seed(0)
model = train(steps=600, save_dir=None, verbose=False)
rng = random.Random(1)
words = rng.sample(TRAIN_WORDS, 14)
typos = [make_typo(w, rng) for w in words]

full_batch_step(model, typos, words)
g_full = torch.cat([p.grad.flatten() for p in model.parameters()]).clone()
grad_cache_step(model, typos, words, chunk_size=2)
g_cache = torch.cat([p.grad.flatten() for p in model.parameters()])
print('largest difference:', (g_full - g_cache).abs().max().item())        # about 1e-6: rounding only

for chunk in (None, 7, 2, 1):
    kb = peak_activation_bytes(model, typos, words, chunk_size=chunk) / 1000
    print('chunk', chunk or 'whole batch', ':', round(kb), 'KB')
```

| chunk size | activations kept at the peak |
|---|---|
| whole batch (14) | 984 KB |
| 7 | 485 KB |
| 2 | 209 KB |
| 1 | 154 KB |

The numbers do not fall as $1/\text{chunk}$ because PyTorch's count includes the weights it saves for backward (about 126 KB here, fixed). For the activations alone, chunk 2 is about 10× smaller than the whole batch.
With real models the weights are shared and activations dominate, so the saving scales with the batch.

Now the point of it all: same memory, a very different embedder. 3 seeds, recall@1 (`python -m models.example.gradcache`):

| training | words seen in training | held-out words |
|---|---|---|
| batch 2, plain (2 texts of activations at a time) | 72% | 68% |
| batch 14 + **GradCache**, chunk 2 (the same memory) | **96%** | **82%** |
| batch 14, plain (7× the activation memory) | 96% | 82% |

GradCache reproduces the big-batch row exactly, with the memory of the small-batch row, as promised. These agree with the table in [I22](../2_intermediate/22_contrastive_learning.md).

## Check yourself

1. Why is the first forward pass done under `torch.no_grad()`, if we then run the model again?

<details><summary>Answer</summary>

Because it only needs the embeddings, for the loss. Not keeping the graph is what saves the memory. The second forward pass, one chunk at a time, builds the graph that backward needs.
</details>

2. What if the model uses dropout?

<details><summary>Answer</summary>

The second forward pass must give *the same* embeddings as the first, or the cached gradient belongs to a different function. So the random state has to be saved before each chunk in step 1 and restored in step 3. (Our model has no dropout, as most LLMs.)
</details>

3. Does GradCache help if the chunk is as large as the batch?

<details><summary>Answer</summary>

No: it is the ordinary step with an extra forward pass. It pays off only when memory forces chunks smaller than the batch you want.
</details>

<details><summary>Going deeper</summary>

- **Same trick as checkpointing**, one level up: checkpointing recomputes activations *inside* the model to save memory; GradCache recomputes the whole model's forward to save memory *across the batch*. They combine: checkpoint each chunk's layers, and the memory shrinks again.
- **Across GPUs** ([A05](05_distributed_training.md)): the embeddings are cheap, so each GPU embeds its slice, an **all-gather** shares all embeddings, every GPU computes the (same) loss, and each uses its own part of the cache. This is how very large embedding batches (tens of thousands) are trained.
- **Origin:** Gao et al., 2021, *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup*.
- **Next:** the same loss, with images on one side: [A08 · CLIP embeddings](08_clip_embeddings.md).
</details>

---
[Course map](../../README.md) · Prev: [A05 · Distributed training: DDP, ZeRO and FSDP](05_distributed_training.md) · Next: [A07 · Images as tokens: a small vision transformer](07_images_as_tokens.md)
