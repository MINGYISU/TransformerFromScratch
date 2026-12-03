# A03 · Mixture of experts (MoE)

**Track: 🔴 Advanced**

> In one sentence: replace the one big feed-forward layer by many smaller **experts** and a **router** that sends each token to only a few of them, so a model can hold many times more
> parameters than it uses for any one token.

## Before we start: a quick recap

- **The feed-forward layer** ([I06](../2_intermediate/06_residual_and_feed_forward.md), [I16](../2_intermediate/16_swiglu.md)) acts on each token alone, and holds about two thirds of a block's parameters ($8E^2$ against attention's $4E^2$).
- **Top-$k$** ([I11](../2_intermediate/11_sampling_strategies.md)): keep the $k$ highest scores and renormalise with a softmax. Routing is the same operation applied to *experts* instead of tokens.
- **Cross-entropy and softmax** ([B08](../1_basic/08_softmax.md), [B09](../1_basic/09_cross_entropy.md)) and **auxiliary losses** ([A11](11_rlhf.md): a second loss term that keeps training in check).
- A parameter you do not **use** for a token costs no compute for that token.

## The idea

Scaling parameters improves models, but compute per token grows with them. MoE breaks that link (Shazeer 2017; Switch Transformer 2021; Mixtral and DeepSeek-V3 for LLMs):
keep the attention layers as they are, and replace each feed-forward layer by $N$ **expert** feed-forward layers plus a **router**.

For one token $x$:

1. The router, a small linear layer, scores the experts: $s = W_r x$, then $g = \text{softmax}(s)$.
2. Pick the **top-$k$** experts (often $k = 1$ to $8$).
3. Output $= \sum_{i \in \text{top-}k} w_i \cdot \text{Expert}_i(x)$, where the weights $w_i$ are the chosen $g_i$, renormalised to sum to 1.

Total parameters grow with $N$; the work per token only with $k$. DeepSeek-V3 has 671B parameters but uses 37B per token; Mixtral 8x7B has 47B and uses 13B.

**Shared experts** (DeepSeek): a few experts that *every* token passes through, in addition to the routed ones. They learn what all tokens need, so the routed experts can specialise.

### The load-balancing problem

Routers fall into a trap: an expert that gets a few more tokens trains faster, becomes better, and gets even more tokens. Some experts end up doing everything and others nothing: wasted parameters, and in a real cluster, idle GPUs. Two fixes:

**Auxiliary loss** (Switch Transformer). Let $f_i$ be the fraction of tokens whose choice is expert $i$, and $P_i$ the average router probability of expert $i$. Add $\alpha\, N \sum_i f_i P_i$ to the loss.
It equals 1 when load is perfectly even and grows when it is concentrated. The catch: it is a second objective that competes with the language-modelling loss.

**Bias balancing** (DeepSeek-V3). Give every expert a bias $b_i$ added to its score **only when selecting** the top-$k$ (not when computing mixing weights). After each step: lower $b_i$ for overloaded experts, raise it for underloaded ones. No extra loss and no gradient interference: the balancing is a controller, not a gradient.

## By hand

4 experts, 1 token each of 8 tokens, top-1. Suppose the experts got $[4, 0, 2, 2]$ tokens, so $f = [0.5, 0, 0.25, 0.25]$, and the router's average probabilities are $P = [0.4, 0.1, 0.3, 0.2]$. Then
$\text{aux} = 4 \times (0.5 \cdot 0.4 + 0 \cdot 0.1 + 0.25 \cdot 0.3 + 0.25 \cdot 0.2) = 4 \times 0.325 = 1.3 > 1$. A balanced router ($f = P = 0.25$ each) gives exactly $4 \times 4 \times 0.0625 = 1$.

Bias update with step 0.01: expert 0 is overloaded (4 tokens against a mean of 2), so $b_0$ drops by 0.01; expert 1 got nothing, so $b_1$ rises by 0.01. Next step, expert 1 is more likely to make the top-$k$.

## Code

`MoE` in [`modules/moe.py`](../../modules/moe.py), the core of its forward pass:

```python
import torch
from modules.function import softmax

def moe_forward(tokens, router, experts, top_k, selection_bias=0.0):
    affinity = softmax(router(tokens))                                      # [N, n_experts]
    chosen = (affinity + selection_bias).topk(top_k, dim=-1).indices        # the bias affects who is picked...
    weights = affinity.gather(-1, chosen)                                   # ...not how much they count
    weights = weights / weights.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(tokens)
    for e, expert in enumerate(experts):
        rows, slot = (chosen == e).nonzero(as_tuple=True)                   # the tokens that picked expert e
        if len(rows):
            out = out.index_add(0, rows, weights[rows, slot].unsqueeze(-1) * expert(tokens[rows]))
    return out
```

Each expert only runs on the tokens that chose it. (Real systems put different experts on different GPUs and ship the tokens there with an all-to-all exchange: *expert parallelism*, [A05](05_distributed_training.md).)

## Try it

```python
from modules.moe import MoE

torch.manual_seed(0)
moe = MoE(embed_dim=32, hidden_dim=16, n_routed=4, top_k=2)
x = torch.randn(2, 6, 32)
print(moe(x).shape)                                    # [2, 6, 32]: a drop-in for the feed-forward layer
print('tokens per expert:', moe.last_counts)           # 12 tokens x 2 choices = 24 assignments over 4 experts
print('aux loss:', moe.aux_loss.item())                # about 1 when balanced

# top_k = all experts: the layer is just the weighted sum of every expert
dense = MoE(32, 16, n_routed=3, top_k=3)
weights = softmax(dense.router(x))
by_hand = sum(weights[..., e:e + 1] * expert(x) for e, expert in enumerate(dense.experts.modules))
print(torch.allclose(dense(x), by_hand, atol=1e-5))    # True
```

We trained the fruit model with MoE feed-forward layers: 4 experts per layer, 2 chosen per token, each expert half the size of the dense layer (so about the same compute per token as the dense model), and compared the balancing methods
(`python -m models.modern.moe_experiments`, 3 seeds, 400 steps). The last columns show the share of tokens each expert received in layer 1, from the busiest to the least busy:

| balancing | final loss | busiest ... least busy |
|---|---|---|
| none | 0.19 | 0.31, 0.28, 0.22, 0.20 |
| auxiliary loss (0.05) | 0.16 | 0.27, 0.26, 0.25, 0.22 |
| bias (DeepSeek-V3) | 0.16 | 0.27, 0.26, 0.25, 0.22 |

Even in this tiny model, the unbalanced router drifts (one expert gets 55% more tokens than another) and both methods even it out. At real scale, without balancing the collapse is far more severe.
Balanced experts also use all their parameters, which shows up here as a lower loss.

## Check yourself

1. A model has 64 experts and uses top-2. What fraction of its feed-forward parameters does a token use?

<details><summary>Answer</summary>

$2/64 = 3\%$ (plus any shared experts). The attention layers, which are dense, are used by every token in full.
</details>

2. Why does DeepSeek-V3 add the balancing bias to the selection score but not to the mixing weights?

<details><summary>Answer</summary>

The bias is a traffic controller: it should change *which* experts receive tokens, not how strongly their outputs are weighted, otherwise it would distort the model's output and the language-modelling gradient. Keeping it out of the weights makes balancing independent of the loss.
</details>

<details><summary>Going deeper</summary>

- **Capacity and dropped tokens.** In parallel hardware each expert has a fixed *capacity* (tokens per batch). Extra tokens overflow and are skipped (they pass through the residual path only), which is another reason balance matters.
- **Router z-loss** penalises large router logits, which keeps routing numerically stable.
- **Fine-grained experts.** DeepSeek uses many small experts rather than a few large ones (256 routed + 1 shared per layer, top-8) so tokens can combine experts in many more ways. Also, its first few layers stay dense.
- **Reading the real code:** `DeepseekV3MoE` and `DeepseekV3TopkRouter` in [OpenModelLab](https://github.com/MINGYISU/OpenModelLab), which adds *group-limited routing* (pick groups of experts first, then experts inside them) to cut communication.
</details>

---
[Course map](../../README.md) · Prev: [A02 · Multi-head latent attention (MLA)](02_multi_head_latent_attention.md) · Next: [A04 · Memory and numerical precision](04_memory_and_precision.md)
