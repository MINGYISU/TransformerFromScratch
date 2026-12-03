# I12 · Bandits: learning from rewards

**Track: 🟡 Intermediate**

> In one sentence: keep an average of what each action paid so far, usually pick the best one (**exploit**),
> but sometimes try another one (**explore**) — or you may never find the real best.

## The idea

Back to the three slot machines of [lesson I11](11_what_is_rl.md) (they pay with hidden probabilities 0.3, 0.5, 0.7).
The simplest plan: remember the **average reward** of each machine, and play the one with the best average.

The catch: you only learn about machines you actually play. If the first pulls are unlucky, a good machine
can look bad — and if you never try it again, you never find out.

## By hand

Start with all averages at 0. Always play the best-looking machine (ties: the first one):

| pull | averages before | play | reward | machine 0 average after |
|---|---|---|---|---|
| 1 | 0, 0, 0 | 0 | 0 | 0 / 1 = 0 |
| 2 | 0, 0, 0 | 0 | 1 | 1 / 2 = 0.5 |
| 3 | **0.5**, 0, 0 | 0 | 0 | 1 / 3 = 0.33 |
| 4 | **0.33**, 0, 0 | 0 | … | … |

Machine 0 is the *worst* machine, but its average stays above 0, and machines 1 and 2 still look like 0 because
we've never played them. This **greedy** player is stuck forever.

The fix, **ε-greedy**: with a small probability $\varepsilon$ (say 0.1), ignore the averages and play a random machine.
Every machine keeps getting tried, so every average slowly becomes correct.

To update an average without storing every reward: after the $n$-th reward $r$ of a machine,

```math
\text{new average} = \text{old average} + \frac{1}{n} \left( r - \text{old average} \right)
```

"Move towards the new reward, by a smaller step the more you've seen." (Check: old 0.5 after 2 pulls, reward 0 → $0.5 + \frac13(0 - 0.5) = 0.33$, as in the table.)

## Code

`epsilon_greedy` in [`models/rl/bandit.py`](../../models/rl/bandit.py), simplified:

```python
import random
from models.rl.bandit import Bandit

def epsilon_greedy(bandit, steps=500, epsilon=0.1, seed=0):
    rng = random.Random(seed)
    counts, values, total = [0, 0, 0], [0.0, 0.0, 0.0], 0.0
    for _ in range(steps):
        if rng.random() < epsilon:
            action = rng.randrange(3)                              # explore
        else:
            action = max(range(3), key=lambda a: values[a])        # exploit
        reward = bandit.pull(action)
        counts[action] += 1
        values[action] += (reward - values[action]) / counts[action]   # running average
        total += reward
    return values, counts, total / steps
```

## Try it

```python
for eps in (0.0, 0.1):
    values, counts, average = epsilon_greedy(Bandit(seed=0), epsilon=eps)
    print(f'ε = {eps}: averages {[round(v, 2) for v in values]}, plays {counts}, reward per pull {average:.2f}')
# ε = 0.0 never plays machines 1 and 2; ε = 0.1 finds machine 2 and plays it most of the time
```

Averaged over 20 runs of 500 pulls ([`models/rl/experiments.py`](../../models/rl/experiments.py)):

![bandit strategies](../figures/29_bandits.png)

| strategy | reward per pull (best possible 0.70) |
|---|---|
| greedy ($\varepsilon = 0$) | 0.30 — stuck on a bad machine |
| ε-greedy ($\varepsilon = 0.1$) | 0.63 |
| ε-greedy ($\varepsilon = 0.3$) | 0.63 — finds the best faster, but wastes more pulls exploring |
| UCB (Going deeper) | 0.61 |
| Thompson sampling (Going deeper) | **0.67** |
| REINFORCE ([lesson I13](13_policy_gradient.md)) | 0.66 |

This is the **exploration–exploitation trade-off**, and it never goes away: an LLM in RL can only learn from
answers it actually writes. If it never tries a good kind of answer, no reward will ever tell it about it.

## Check yourself

1. With $\varepsilon = 0.1$ and 3 machines, how often does the player pick a machine that is *not* the best-looking one?
2. Why is a bigger $\varepsilon$ not always better?

<details><summary>Answers</summary>

1. It explores 10% of the time and picks one of 3 machines at random, so 2 out of 3 of those are not the best-looking:
   $0.1 \cdot \frac23 \approx 6.7\%$ of pulls.
2. Once you know which machine is best, every exploring pull is a pull on a worse machine. You pay for information
   you no longer need. (Common fix: start with a big $\varepsilon$ and shrink it over time.)
</details>

<details><summary>Going deeper: UCB and Thompson sampling — smarter exploring</summary>

ε-greedy explores *blindly*: it keeps trying the machine it already knows is bad. Two smarter ideas:

**UCB (Upper Confidence Bound).** "Optimism when unsure": add a bonus that is big for machines you've rarely played.
At pull $t$, play the machine with the highest

```math
\text{average}_a + c \sqrt{\frac{\ln t}{n_a}}
```

where $n_a$ is how often machine $a$ was played. A rarely played machine has a large bonus until you've seen enough of it.

**Thompson sampling.** Keep a *belief* about each machine's win probability: after $w$ wins and $l$ losses it's the
distribution $\text{Beta}(w + 1, l + 1)$ (wide when you've seen little, narrow when you've seen a lot). Each pull, draw one
guess from every belief and play the machine with the best guess. Uncertain machines sometimes draw high guesses, so they
get explored exactly as much as their uncertainty deserves.

```python
from models.rl.bandit import ucb, thompson
print(round(sum(ucb(Bandit(seed=0))['rewards']) / 500, 2), round(sum(thompson(Bandit(seed=0))['rewards']) / 500, 2))
```
</details>

---
[Course map](../../README.md) · Prev: [I11 · What is reinforcement learning?](11_what_is_rl.md) · Next: [I13 · Policy gradient (REINFORCE)](13_policy_gradient.md)
