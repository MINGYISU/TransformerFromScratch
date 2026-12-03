# A14 · DPO and its relatives: IPO, SimPO, and likelihood displacement

**Track: 🔴 Advanced**

> In one sentence: DPO only asks that the chosen answer gain **more** probability than the rejected one, and that is not the same as asking that the chosen answer become **likely**: both can fall, the rejected one faster.
> This **likelihood displacement** is why DPO sometimes makes models worse, and why variants (IPO, DPO + a supervised term, SimPO) change the loss.

## Before we start: a quick recap

- **The DPO loss** ([A12](12_dpo.md)): $-\log\sigma\big(\beta\,[\,\Delta_{\text{chosen}} - \Delta_{\text{rejected}}\,]\big)$, where $\Delta = \log\pi(y) - \log\pi_{\text{ref}}(y)$ is how much an answer gained. Our run invented words such as `corry` and `meer`, and did it more at high learning rates.
- **Probabilities sum to 1** ([B08](../1_basic/08_softmax.md)): if the probability of one answer falls, it goes up for something else. Pushing the rejected answer down releases probability that lands *somewhere*, and nothing says it lands on the chosen answer.
- **Bradley–Terry** ([A10](10_reward_models.md)): the sigmoid loss never reaches zero; a larger margin is always a little better, so the gradient never fully stops.

## The idea

**The margin is all that DPO sees.** Call $m = \Delta_{\text{chosen}} - \Delta_{\text{rejected}}$. The loss $-\log\sigma(\beta m)$ falls when $m$ grows, no matter how: $\Delta_{\text{chosen}} = +1, \Delta_{\text{rejected}} = -1$ and $\Delta_{\text{chosen}} = -3, \Delta_{\text{rejected}} = -5$ have the same margin 2 and the same loss.
The second is a disaster if you want good answers, because the **chosen answer is now less likely than before**. It happens when chosen and rejected share most of their tokens (the same prefix, the same style): pushing the rejected one down drags the chosen one down with it, and the cheapest way to widen the gap is to lower the rejected one a lot.

The sigmoid also never stops. As $m$ grows, the gradient shrinks but is never 0, so with a high learning rate or many steps DPO drives the rejected log-probability to $-\infty$ and takes everything near it too (that's where our invented words come from).

**Three fixes**, each changing one thing:

| method | change | what it fixes |
|---|---|---|
| **IPO** (Azar et al., 2023) | replace $-\log\sigma$ by a square: $\big(m - \tfrac{1}{2\beta}\big)^2$ | the margin has a **target**, and there is no push beyond it |
| **DPO + NLL** (RPO, Pang et al., 2024) | add $\alpha \cdot (-\log\pi(y_{\text{chosen}})/\text{length})$ | pulls the chosen answer **up**, directly |
| **SimPO** (Meng et al., 2024) | drop the reference model; reward = average log-prob per token; require a margin $\gamma$ | saves a model in memory, and length is normalised; but nothing anchors the model to the start |

**The leash, revisited.** DPO's built-in KL leash came from comparing with $\pi_{\text{ref}}$. All three variants are different answers to "how do I stop the policy from drifting while the margin grows?", and all are heuristics: only RLHF's actual KL penalty is a *guarantee*, and even that is only as good as its reward model.

## By hand

$\beta = 0.5$. Two policies with the same DPO margin $m = 2$ and the same loss $-\log\sigma(1) = 0.31$:

| | $\Delta_{\text{chosen}}$ | $\Delta_{\text{rejected}}$ | margin | DPO loss | chosen answer |
|---|---|---|---|---|---|
| A | 0 | −2 | 2 | 0.31 | as likely as before |
| B | −3 | −5 | 2 | 0.31 | **20× less likely** ($e^{-3} = 0.05$) |

DPO cannot tell A from B. With the supervised term, $\alpha = 1$, and a one-token answer: A pays $-\log\pi(y_c) = 4$ (say the chosen answer had $\log\pi_{\text{ref}} = -4$), B pays 7. Now A is better.

IPO with $\beta = 0.5$: the target margin is $\frac{1}{2\beta} = 1$. At $m = 1$ the loss is $0$; at $m = 2$ it is $(2-1)^2 = 1$; at $m = 5$ it is $16$. IPO **punishes** a margin that is too large, DPO rewards it.

## Code

In [`modules/rl.py`](../../modules/rl.py), next to `dpo_loss` from A12. All take sequence log-probabilities, shape `[N]`:

```python
import torch
from modules.function import log_sigmoid
from modules.rl import dpo_loss

def margin(lp_c, lp_r, ref_c, ref_r):
    return (lp_c - ref_c) - (lp_r - ref_r)                        # chosen's gain minus rejected's gain

def ipo_loss(lp_c, lp_r, ref_c, ref_r, beta=0.1):
    return ((margin(lp_c, lp_r, ref_c, ref_r) - 1 / (2 * beta)) ** 2).mean()        # a target, not a direction

def dpo_nll_loss(lp_c, lp_r, ref_c, ref_r, beta=0.1, chosen_length=1.0, alpha=1.0):
    nll = -(lp_c / chosen_length).mean()                                             # 'make the chosen answer likely', plain SFT
    return dpo_loss(lp_c, lp_r, ref_c, ref_r, beta) + alpha * nll

def simpo_loss(lp_c, lp_r, len_c, len_r, beta=2.0, gamma=0.5):                       # no reference model at all
    return -log_sigmoid(beta * (lp_c / len_c - lp_r / len_r) - gamma).mean()
```

`train_preferences` in [`models/rl/dpo_variants.py`](../../models/rl/dpo_variants.py) is `train_dpo` (A12) with a `loss=` choice, and at the end it measures the displacement on the training pairs: how much $\log\pi(\text{chosen})$ and $\log\pi(\text{rejected})$ moved, and for how many pairs the chosen answer **became less likely**.

## Try it

First the table of the "By hand" section:

```python
z = torch.zeros(1)
for name, (dc, dr) in {'A': (0., -2.), 'B': (-3., -5.)}.items():
    lp_c, lp_r = torch.tensor([-4. + dc]), torch.tensor([-6. + dr])             # the reference had log-probs -4 and -6
    ref_c, ref_r = torch.tensor([-4.]), torch.tensor([-6.])
    print(name, 'DPO %.2f' % dpo_loss(lp_c, lp_r, ref_c, ref_r, 0.5).item(),
          '| DPO + NLL %.2f' % dpo_nll_loss(lp_c, lp_r, ref_c, ref_r, 0.5).item(),
          '| IPO %.2f' % ipo_loss(lp_c, lp_r, ref_c, ref_r, 0.5).item())
```

Now Captain Arr's pairs of A10 to A12 (the pirate who likes the letter r), with a high learning rate, where DPO misbehaves:

```python
import random
from models.rl.common import load_model
from models.rl.preferences import make_pairs, evaluate
from models.rl.dpo_variants import train_preferences

random.seed(0)
policy = load_model()
pairs = make_pairs(policy, 256, seed=0)

for loss in ('dpo', 'dpo+nll'):
    model = load_model()
    stats = train_preferences(model, pairs, loss=loss, lr=1e-3)
    ev = evaluate(model)
    print(f"{loss:8s} chosen {stats['chosen change']:+.2f}  rejected {stats['rejected change']:+.2f}  "
          f"chosen fell in {stats['chosen got less likely']:.0%} of pairs  |  r's {ev['r_per_word']:.2f}  real fruit {ev['real_fruit']:.0%}")
```

Mean of 3 seeds, 200 steps, 256 pairs (`python -m models.rl.dpo_variants`). "Change" is the average change of $\log\pi$ on the training pairs: negative means *less likely than before*.

| learning rate | method | chosen change | rejected change | chosen fell in | r's per word | real fruit |
|---|---|---|---|---|---|---|
| 1e-4 | DPO | +0.12 | −4.50 | 32% | 0.65 | 81% |
| 1e-4 | IPO | +0.17 | −2.28 | 32% | 0.60 | 90% |
| 1e-4 | DPO + NLL | +0.35 | −3.66 | 29% | 0.58 | 82% |
| 1e-4 | SimPO | −0.10 | −6.01 | 34% | 0.62 | 68% |
| 1e-3 | DPO | **−0.94** | −10.15 | 39% | 0.77 | 57% |
| 1e-3 | IPO | −0.32 | −3.21 | 35% | 0.73 | 73% |
| 1e-3 | DPO + NLL | **+0.41** | −7.57 | 26% | 0.61 | **80%** |
| 1e-3 | SimPO | −2.77 | −15.12 | 57% | 0.98 | 43% |

What we see:

- **Displacement is real**, even at the small learning rate: in about a third of the pairs the chosen word is *less* likely after DPO than before. At the high learning rate the average chosen word has lost probability, while the rejected one lost 10 nats ($e^{-10}$, about 1/22,000).
- **The more it pushes, the more words it invents.** DPO at 1e-3 gets more r's (0.77) than IPO (0.73) or DPO + NLL (0.61), but only 57% real fruit. The probability it removes from the rejected words has to go somewhere.
- **DPO + NLL** keeps the chosen answer up (+0.41) and the vocabulary clean (80% real fruit), at the price of fewer r's (0.61 vs 0.77): it moved less. **IPO** moves the rejected answer much less (−3.2 instead of −10.2) and lies between the two.
- **SimPO** with these settings goes furthest and breaks: 43% real fruit. With no reference model there is no anchor. SimPO is sensitive to $\beta$ and $\gamma$ and its authors tune them per model; ours are not tuned. Read this as "SimPO has no safety net", not as "SimPO is bad".

None of these numbers is a ranking of methods in general: the toy task is tiny, and so is the model. The mechanism (chosen falls when rejected is pushed down hard) is what carries over.

## Check yourself

1. Why does DPO lower the chosen answer's probability more when chosen and rejected share many tokens?

<details><summary>Answer</summary>

The shared tokens are in both answers. The gradient that lowers the rejected answer's log-probability lowers those shared tokens, and that lowers the chosen one too. The loss only sees the difference, so it is happy as long as the rejected one falls faster.
</details>

2. What does adding the NLL term cost?

<details><summary>Answer</summary>

It adds a second objective: "copy the chosen answers". It competes with the preference signal (here, fewer r's: 0.61 vs 0.77), and $\alpha$ has to be chosen. It can also hold the model to the style of the chosen answers, even where better answers exist.
</details>

3. Where does the probability go when DPO pushes the rejected answer down?

<details><summary>Answer</summary>

To every other sequence, in proportion to how the model's tokens share it, not only to the chosen one. Some lands on answers that are in no pair at all, which nothing ever checks: invented words, or in real models, odd formats and longer answers.
</details>

<details><summary>Going deeper</summary>

- **When does displacement happen?** Razin et al. (2024) show it is worst when chosen and rejected are *similar* in embedding space, and that filtering pairs that are too similar helps.
- **KTO** (Ethayarajh et al., 2024) needs no pairs, only "this answer was good / bad", which is how many real feedback signals look, and weights losses and gains asymmetrically.
- **Online and iterative DPO:** generate new answers with the *current* policy, label them, train, and repeat. The policy is then trained on answers it can actually produce, which cures the "answers that no pair grades" problem. This is half-way to RL; the other half is [GRPO (A13)](13_grpo_and_verifiable_rewards.md).
- **Next:** the same ideas with a reward that anyone can check, on real reasoning: [A15 · Reasoning models](15_reasoning_models.md).
</details>

---
[Course map](../../README.md) · Prev: [A13 · GRPO and verifiable rewards](13_grpo_and_verifiable_rewards.md) · Next: [A15 · Reasoning models: thinking tokens, many tries, and RL on checkable answers](15_reasoning_models.md)
