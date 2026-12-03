# A17 · Scaling laws: how loss falls with model size, data and compute

**Track: 🔴 Advanced**

> In one sentence: if you make a model bigger, give it more data, or spend more compute, the loss does not fall randomly: over a wide range it follows a **smooth curve** (a power law) that you can measure on small runs and use to plan large ones.
> The same curves also tell you how to split a fixed budget between a bigger model and more training.

## Before we start: a quick recap

- **Parameters** ([B05](../1_basic/05_linear_layer.md) and [A04](04_memory_and_precision.md)): $N$ is the number of numbers the model learns. Our toy models in this lesson have between 2 thousand and 225 thousand.
- **Cross-entropy loss** ([B09](../1_basic/09_cross_entropy.md)): the average $-\log p$ of the correct next token. Even a perfect model cannot go below the **entropy** of the language itself: if the next token is truly 6-way random, some loss is unavoidable.
- **Training experiments** ([I09](../2_intermediate/09_training_experiments.md)): we changed one thing at a time and averaged seeds. We do that here too, with 3 seeds.

## The idea

**A power law is a straight line on log-log paper.** Suppose the loss *above the floor* shrinks as

$$ L(N) - E \;=\; A\,N^{-\alpha} $$

where $E$ is the irreducible loss, $N$ the number of parameters, and $A$, $\alpha$ constants. Taking logs gives $\log(L-E) = \log A - \alpha \log N$: a straight line with slope $-\alpha$. Doubling $N$ multiplies the gap by $2^{-\alpha}$. That is the whole claim of the "scaling laws" papers (Kaplan et al., 2020): the same kind of formula holds for $N$, for the amount of data $D$, and for compute $C$, and it held over many orders of magnitude on real language models.

**Three things can limit a model.** The loss is as bad as the *worst* of them:

| limit | what is too small | what you see |
|---|---|---|
| **size** | the model has too few parameters to store what there is to learn | more data and more steps stop helping |
| **data** | the model has seen too few different examples | it memorises them: tiny training loss, large test loss |
| **compute** | the model was trained for too few steps | the loss is still falling when you stop |

**Compute** is roughly $C \approx 6\,N\,D$ floating-point operations for $N$ parameters and $D$ training tokens (about 2 per parameter per token for the forward pass, 4 for the backward pass). So the same budget $C$ can buy a big model on few tokens, or a small one on many.

**The compute-optimal question.** For a fixed $C$, which $N$ is best? Hoffmann et al. (2022, "Chinchilla") found that for real language models, $N$ and $D$ should grow **together**, roughly $D \approx 20\,N$ tokens, and that many large models of the time were *too big for the data they saw*. This was one reason later models train for far more tokens per parameter. If inference is expensive, people even go beyond that: a smaller model trained longer costs less every time it answers.

*Why this matters.* A large training run costs millions, and you cannot try it twice. Scaling laws let you train 10 small models, draw the line, and read off how a model 100× bigger should do before you pay.

## By hand

Compute: a model with $N = 1$ billion parameters trained on $D = 20$ billion tokens (the "20 per parameter" rule):

$$ C \approx 6 \cdot 10^9 \cdot 2\cdot 10^{10} = 1.2\cdot 10^{20} \text{ FLOPs}. $$

Power law: if the gap is $0.64$ at $N=10^4$ and $\alpha = 0.3$, then at $N=10^5$ it is $0.64 \cdot 10^{-0.3} = 0.32$. A tenfold bigger model halves the gap, and the next tenfold halves it again: improvements come at a constant *price per halving*, never for free.

## Code

[`models/example/scaling.py`](../../models/example/scaling.py). To make everything measurable we use a language we can write down exactly: a **Markov chain** where each token depends on the two before it ($32$ possible tokens, and in each of the $32 \times 32$ contexts only 6 next tokens are allowed, with random probabilities). Because we know the table, we can compute the **entropy**: the best any model could ever do. Here it is $1.678$ (uniform guessing would be $\ln 32 = 3.466$).

```python
import math, torch
from models.example.scaling import Source, make_model, count_parameters, sequence_loss, heldout_loss, fit_power_law

source = Source()
print('best possible loss: %.3f   uniform guessing: %.3f' % (source.entropy(), math.log(32)))

for width in (8, 16, 32):
    print(width, 'features ->', count_parameters(make_model(width)), 'parameters')

# an untrained model is about as good as uniform guessing:
torch.manual_seed(0)
print('untrained: %.2f' % heldout_loss(make_model(16), source, n=64))

# and the line-fitting function recovers a power law we planted:
sizes = [1e3, 1e4, 1e5]
print(fit_power_law(sizes, [2.0 * n ** -0.5 for n in sizes]))     # (A, alpha) = (2.0, 0.5)
```

The models are the `ModernGPT` of lesson [I17](../2_intermediate/17_modern_block.md) (2 layers, 2 heads) with different widths. `train` can draw **fresh sequences at every step** (unlimited data, so only size and steps limit the model) or draw from a **fixed set** of $D$ sequences (data-limited).

## Try it

```bash
python -m models.example.scaling       # about 25 minutes on 8 cores; results in scaling_results.json
```

**A. Bigger models** (unlimited data, 6000 steps of 32 sequences each, mean of 3 seeds):

| width | parameters | test loss | above the floor (1.678) |
|---|---|---|---|
| 8 | 1,816 | 3.386 | 1.708 |
| 16 | 6,672 | 2.769 | 1.091 |
| 24 | 14,712 | 2.289 | 0.611 |
| 32 | 25,696 | 1.898 | 0.220 |
| 48 | 57,072 | 1.741 | 0.063 |
| 64 | 100,416 | 1.721 | 0.043 |
| 96 | 224,736 | 1.710 | 0.032 |

Between 7 thousand and 57 thousand parameters the points fall on a line in log-log space: the fit is $\text{gap} \approx 2.1\cdot 10^{5}\, N^{-1.36}$ (fitted on widths 16 to 48). So here a tenfold bigger model cuts the gap by a factor $10^{1.36} \approx 23$, **much** steeper than the $\alpha \approx 0.08$ reported for real language models, which have no known floor and a far more complex "language".

**This is not a clean power law, and that is the honest result.** Below 7 thousand parameters the model is too small to store the table at all (the gap is 1.7: almost no better than guessing), and above 57 thousand the curve **flattens** (0.063, 0.043, 0.032). The flattening is *not* the floor: the models are still improving when training stops. It is the third limit, **compute**: 6000 steps. Real scaling-law work keeps the training long enough, or measures at matched compute, to avoid exactly this trap. The reliable part is the middle, which is where you would fit and extrapolate, and only a little beyond it.

**B. More data** (one model, width 32, 3000 steps, drawing from a fixed set of $D$ sequences; mean of 3 seeds):

| sequences | train loss at the end | test loss at the end | test loss at its best moment |
|---|---|---|---|
| 64 | 0.002 | 9.22 | 6.12 |
| 256 | 0.023 | 14.98 | 4.52 |
| 1,024 | 2.394 | 4.32 | 3.46 |
| 4,096 | 2.123 | 2.24 | 2.24 |
| 16,384 | 2.078 | 2.11 | 2.11 |

With few sequences the model **memorises**: the training loss goes to about 0, and the test loss ends *far above* uniform guessing (3.47), because the memorised answers are confident and wrong elsewhere. Stopping at the best moment helps but cannot fix it (6.1 with 64 sequences). By 4,096 sequences the train and test loss are nearly equal: the model is no longer data-limited, and from there more data changes little because the *size* of this model limits it (A: width 32 reaches only 1.898 even with unlimited data and more steps).

**C. Compute.** From the checkpoints of the runs in A, the best test loss that fits in each compute budget $C = 6ND$ (with 1,024 tokens per step), and which model got it:

| budget (FLOPs) | best width | at step | test loss |
|---|---|---|---|
| $3\cdot 10^{9}$ | 8 | 250 | 3.448 |
| $3\cdot 10^{10}$ | 16 | 500 | 3.393 |
| $10^{11}$ | 24 | 1000 | 2.865 |
| $3\cdot 10^{11}$ | 32 | 1750 | 2.213 |
| $10^{12}$ | 48 | 2750 | 1.869 |
| $3\cdot 10^{12}$ | 48 | 6000 | 1.741 |

(Caveat: a checkpoint at step 1000 of a 6000-step run has not gone through the whole learning-rate decay, so these are slightly pessimistic for short budgets.) The pattern is the compute-optimal one: **the best model grows with the budget**. A small model wins early because it learns fast per step; a big model is worth its price only when you can afford to train it long enough to use its capacity. The best choice for each budget traces a curve, the "compute-optimal frontier".

## Exercises

1. A model has $N = 7\cdot 10^{9}$ parameters. How many tokens does the "20 per parameter" rule suggest, and about how many FLOPs does training cost?

<details><summary>Answer</summary>

$D = 20 \cdot 7\cdot 10^9 = 1.4\cdot 10^{11}$ tokens. $C \approx 6 \cdot 7\cdot 10^9 \cdot 1.4\cdot 10^{11} = 5.9\cdot 10^{21}$ FLOPs.
</details>

2. In table A the loss gap goes 0.063, 0.043, 0.032 for 57 thousand, 100 thousand and 225 thousand parameters. Can we conclude $\alpha \approx 0.5$ for models of this size?

<details><summary>Answer</summary>

Not really. These models were all stopped while still improving, so the gap measures how far training got, not how much capacity matters. A law fitted there would describe the step budget. To measure the effect of size, give every size enough steps (or compare at equal compute).
</details>

3. In table B, why is the test loss with 256 sequences (14.98) *worse* than with 64 (9.22), though it has more data?

<details><summary>Answer</summary>

Both memorise; with more sequences the model had more (wrong) things to memorise confidently, and the run kept going to the end of 3000 steps. At the *best moment* the order is as expected (4.52 beats 6.12). The final number measures overfitting, the best-moment number measures what the data can teach. This is why real training watches a held-out loss and stops, or uses regularisation, when data is scarce.
</details>

<details><summary>Going deeper</summary>

- **Kaplan et al. (2020), "Scaling laws for neural language models"**: loss as a power law in $N$, $D$ and $C$ over seven orders of magnitude. **Hoffmann et al. (2022)** re-measured and found that data had been undervalued.
- **Beyond the loss:** some abilities appear to switch on at a scale ("emergence"); others look sudden only because of the metric used (accuracy is all-or-nothing, loss is smooth). Be careful with that claim.
- **Data quality and repetition:** the laws assume fresh data. Repeating data a few times costs little; many times, as in B, is memorisation.
- **Limits of the law:** the floor is unknown for real text, the exponents depend on architecture and data, and extrapolating far beyond the measured range is a bet, not a guarantee.
- **Related lessons:** the cost of a bigger model in memory ([A04](04_memory_and_precision.md)) and of training it across machines ([A05](05_distributed_training.md)).
</details>

---
[Course map](../../README.md) · Prev: [A16 · Induction heads: how a transformer learns to copy](16_induction_heads.md) · Next: [A18 · Probing: what does a model know at each layer, and does it use it?](18_probing.md)
