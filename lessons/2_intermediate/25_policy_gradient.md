# I25 · Policy gradient (REINFORCE)

**Track: 🟡 Intermediate**

> In one sentence: after each try, nudge the policy's scores so that the action you took becomes **more** likely
> if it went better than usual, and **less** likely if it went worse — that's just cross-entropy on your own
> choice, weighted by how good it was.

## The idea

[Lesson I24](24_bandits.md) kept a table of averages. That's fine for 3 machines, but an LLM has to choose among
87 tokens after *every possible text* — far too many situations for a table. An LLM is a **policy**: scores → softmax →
probabilities. So let's learn the way we always do: change the scores with gradients.

In supervised learning we knew the right answer $y$ and minimised $-\log p(y)$, which pushes $p(y)$ up.
In RL we don't know the right answer — but we know what we **did** ($a$) and how it **went** ($r$). So:

- went better than usual → treat our own action as if it were the right answer: push $\log \pi(a)$ **up**;
- went worse than usual → push it **down**.

"Than usual" is a **baseline** $b$, e.g. the average reward so far. The difference is called the **advantage**:

```math
A = r - b \qquad\qquad \text{loss} = -A \cdot \log \pi(a)
```

Compare with cross-entropy, $-\log p(y)$: it's the same thing, with our own sample $a$ as the label, multiplied by $A$.
This is **REINFORCE** (Williams, 1992), the simplest **policy-gradient** method.

## By hand

Scores $[0, 0, 0]$, so $\pi = [\frac13, \frac13, \frac13]$. We play machine 2 and win: $r = 1$. The baseline (average so far) is $b = 0.5$, so $A = +0.5$.

The gradient of $\log \pi(a)$ with respect to the scores is simple (it's the same as for cross-entropy):
"1 for the chosen action, minus the probabilities":

```math
\frac{\partial \log \pi(2)}{\partial \text{scores}} = [0, 0, 1] - [\tfrac13, \tfrac13, \tfrac13] = [-\tfrac13, -\tfrac13, \tfrac23]
```

One gradient step with learning rate 0.3 moves the scores by $0.3 \cdot A \cdot [-\frac13, -\frac13, \frac23] = [-0.05, -0.05, +0.10]$,
and $\pi(2)$ rises from 0.333 to **0.368**. Had we lost ($r = 0$, $A = -0.5$), the step would go the other way and $\pi(2)$ would fall.

## Code

[`modules/rl.py`](../../modules/rl.py) and `reinforce_bandit` in [`models/rl/bandit.py`](../../models/rl/bandit.py), simplified:

```python
import torch
from modules.function import softmax, log_softmax
from modules.optim import SGD
from models.rl.bandit import Bandit

def reinforce_loss(log_probs, advantages):
    return -(advantages.detach() * log_probs).mean()       # detach: the reward is a fixed number, not something to train

def reinforce_bandit(bandit, steps=300, lr=0.3, baseline=True, seed=0):
    torch.manual_seed(seed)
    scores = torch.zeros(3, requires_grad=True)            # the policy's parameters
    opt = SGD([scores], lr=lr)
    average = 0.0
    for t in range(1, steps + 1):
        action = torch.multinomial(softmax(scores.detach()), num_samples=1).item()   # 1. act
        reward = bandit.pull(action)                                                 # 2. get scored
        advantage = reward - (average if baseline else 0.0)
        loss = reinforce_loss(log_softmax(scores)[action], torch.tensor(advantage))  # 3. learn
        opt.zero_grad()
        loss.backward()
        opt.step()
        average += (reward - average) / t                  # running average = the baseline
    return softmax(scores.detach())
```

## Try it

The by-hand step, checked with autograd:

```python
scores = torch.zeros(3, requires_grad=True)
log_softmax(scores)[2].backward()
print(scores.grad)                                          # [-1/3, -1/3, 2/3]
new_scores = 0.3 * 0.5 * scores.grad                        # one step with lr 0.3 and advantage 0.5
print(softmax(new_scores)[2].item())                        # 0.368
```

And the whole learning loop. Nobody ever tells the policy which machine is best:

```python
print(reinforce_bandit(Bandit(seed=0)).tolist())            # most of the probability on machine 2
```

## Why the baseline matters

Without a baseline, the advantage is just the reward. With rewards of 0 and 1 that still works. But imagine every
pull also returned a 1-coin bonus, so every reward is 1 or 2: now **every** action gets pushed up, the bad ones too —
only slightly less. The policy still drifts the right way on average, but it's extremely noisy:

![REINFORCE with and without baseline](../figures/30_baseline.png)

| (20 runs, 300 pulls, rewards 1 or 2) | p(best machine) at the end | runs that end up preferring a worse machine |
|---|---|---|
| with baseline | 0.84 ± 0.04 | 0 / 20 |
| no baseline | 0.72 ± 0.30 | 4 / 20 |

Subtracting a baseline doesn't change *which way* the policy moves on average — it only removes noise.
Every RL method for LLMs in the next lessons has some kind of baseline.

## Check yourself

1. The advantage of an action is negative. What happens to its probability, and to the others'?
2. Why `advantages.detach()`?

<details><summary>Answers</summary>

1. Its probability goes down; since softmax probabilities add up to 1, the other actions' probabilities go up.
2. The reward and the baseline are just numbers that measure how good an action was — we don't want gradients to try
   to change *them*. Only $\log \pi(a)$ should be trained.
</details>

<details><summary>Going deeper: where the formula comes from (the log-derivative trick)</summary>

We want to maximise the expected reward $J(\theta) = \sum_a \pi_\theta(a)\, r(a)$. Its gradient is

```math
\nabla_\theta J = \sum_a r(a) \nabla_\theta \pi_\theta(a) = \sum_a \pi_\theta(a)\, r(a)\, \nabla_\theta \log \pi_\theta(a) = \mathbb{E}_{a \sim \pi}\big[ r(a)\, \nabla_\theta \log \pi_\theta(a) \big]
```

using $\nabla \pi = \pi \nabla \log \pi$. The last form is an *average over actions we sample*, so one sample gives an
(noisy but unbiased) estimate: exactly the gradient of our loss (with a minus sign, because we minimise).

Subtracting any baseline $b$ that doesn't depend on the action keeps the estimate unbiased, because
$\sum_a \pi(a) \nabla \log \pi(a) = \nabla \sum_a \pi(a) = \nabla 1 = 0$.

**Entropy bonus.** RL tends to make the policy very sure of itself very fast, which stops exploration. A common fix is to
add a small reward for staying uncertain: $\text{loss} - c \cdot H(\pi)$, where $H(\pi) = -\sum_a \pi(a) \log \pi(a)$.
</details>

---
[Course map](../../README.md) · Prev: [I24 · Bandits: learning from rewards](24_bandits.md) · Next: [I26 · Post-training, the complete picture](26_post_training_complete_picture.md)
