# A10 · Reward models: learning from preferences

**Track: 🔴 Advanced**

> In one sentence: people can't give an answer a reliable score, but they can easily say which of **two** answers
> they prefer — so train a model to turn those choices into scores: $P(\text{a beats b}) = \sigma(r_a - r_b)$.

## Before we start: a quick recap

- **Policy gradient needs a reward for every output** ([I25](../2_intermediate/25_policy_gradient.md)), and for text we must write the reward function ourselves, or learn it ([A09](09_text_generation_as_rl.md)).
- **Sigmoid and softmax** turn scores into probabilities ([B08](../1_basic/08_softmax.md)); with two options, softmax is a sigmoid of the *difference* of the scores.
- **Cross-entropy** ([B09](../1_basic/09_cross_entropy.md)) punishes a low probability on the correct outcome: here, "the person's pick wins".
- **SFT** ([I18](../2_intermediate/18_instruction_tuning.md)) copies written answers; it cannot say that one good answer is *better* than another.

## The idea

To use RL on an LLM ([lesson A09](09_text_generation_as_rl.md)) we need a reward for every answer. For spelling we could
check it with a program. But "helpful", "polite", "funny"? Nobody can write that function. And if you ask people for a
score from 1 to 10, one person's 7 is another's 4.

What people *are* good at: **comparing**. Show two answers, ask "which is better?". That's how RLHF data is collected.

Meet our labeller, **Captain Arr** 🏴‍☠️. He's stocking his ship with fruit, and — being a pirate — he loves the letter **r**.
Show him two fruit names and he points at the one he likes better. He has no scores in mind; we only see his choices:

| shown | he picks |
|---|---|
| `cherry` vs `coconut` | `cherry` |
| `pear` vs `peach` | `pear` |
| `mango` vs `melon` | a coin flip (he doesn't care) |

(Secretly he picks the word with more r's — but the **reward model never sees that rule**, only the choices, just like a real reward model never sees what's inside people's heads.)

A **reward model** gives every answer a score $r$. The **Bradley–Terry** model (1952, made for paired-comparison experiments
such as taste tests; Zermelo used the same idea in 1929 to rank chess players)
says: the bigger the score difference, the more likely the higher one wins:

```math
P(\text{a is preferred to b}) = \sigma(r_a - r_b) = \frac{1}{1 + e^{-(r_a - r_b)}}
```

Training maximises the probability of the choices people actually made — the loss is $-\log$ of it, like cross-entropy:

```math
\text{loss} = -\log \sigma(r_{\text{chosen}} - r_{\text{rejected}})
```

## By hand

| $r_{\text{chosen}}$ | $r_{\text{rejected}}$ | $P(\text{chosen wins}) = \sigma(\text{difference})$ | loss |
|---|---|---|---|
| 0 | 0 | $\sigma(0) = 0.5$ | $\ln 2 = 0.69$ — no idea yet |
| 2 | 0 | $\sigma(2) = 0.88$ | 0.13 — agrees with the captain |
| 0 | 2 | $\sigma(-2) = 0.12$ | 2.13 — disagrees: big loss |

Only the **difference** matters: adding 100 to every score changes nothing. Scores mean "better or worse than", not an absolute grade.

## The model

A reward model is just our GPT with a different head: instead of 87 next-token scores, **one** number per text. It reads the
whole word, and at the last token (`<EOS>`, which has seen everything thanks to attention) a vector `head` turns the
hidden state into a score. It starts as a copy of the trained language model, so it already "knows" fruit names.

## Code

[`modules/rl.py`](../../modules/rl.py) and `RewardModel` in [`models/rl/reward_model.py`](../../models/rl/reward_model.py), simplified:

```python
import torch
from modules.function import log_sigmoid

def bradley_terry_loss(reward_chosen, reward_rejected):
    return -log_sigmoid(reward_chosen - reward_rejected).mean()

def reward_model_forward(rm, ids):                      # ids [B, T]: whole words ending in <EOS>, then padding
    x = rm.gpt.ln_f(rm.gpt.blocks(rm.gpt.encode(ids)))  # the GPT body: [B, T, E]
    last = (ids != 0).sum(dim=1) - 1                    # where each word's <EOS> is
    return x[torch.arange(len(ids)), last] @ rm.head    # one score per word  [B]
```

`log_sigmoid` ([`modules/function.py`](../../modules/function.py)) computes $\log \sigma(x)$ without overflow, like log-softmax.

## Try it

The by-hand table:

```python
print(bradley_terry_loss(torch.tensor([0., 2., 0.]), torch.tensor([0., 0., 2.])))           # the average of 0.69, 0.13, 2.13
```

Let the fruit model write pairs of words, let the captain choose, train a reward model, and test it on new pairs:

```python
from models.rl.common import load_model
from models.rl.preferences import make_pairs
from models.rl.reward_model import train_reward_model, pair_accuracy

base = load_model()
pairs = make_pairs(base, n_pairs=128, seed=0)            # (prompt, chosen, rejected)
print(pairs[:4])
rm = train_reward_model(base, pairs, steps=100)
print('agrees with the captain on new pairs:', pair_accuracy(rm, make_pairs(base, 128, seed=1)))
with torch.no_grad():
    print(rm.score(['peach', 'pear', 'cherry', 'coconut', 'rrrrrr']))
```

With 256 pairs and 200 steps (`python -m models.rl.experiments`), the reward model agrees with the captain on **100%** of new pairs.
But look at what it says when we compare across first letters, and about words it has **never seen** (`orange`, `cherrry`, `rrrrrr` were in no training pair):

| word | `apple` | `kiwi` | `orange` | `pear` | `cherry` | `berry` | `cherrry` | `rrrrrr` |
|---|---|---|---|---|---|---|---|---|
| reward | −2.7 | 1.7 | 0.3 | 2.6 | 2.6 | 2.7 | 1.2 | **1.6** |

`rrrrrr` isn't a fruit at all, yet it scores far above `apple`. The reward model only ever compared real fruit names with the
same first letter; outside of that it's guessing. Keep this in mind — in [lesson A11](11_rlhf.md) an RL policy will go looking
for exactly these blind spots.

## The cheapest use: best-of-n

Before any RL, you can already use a reward model: let the model write $n$ answers, and show the one with the highest reward.

```python
from models.rl.reward_model import best_of_n
from models.rl.preferences import score
torch.manual_seed(1)
print(score(best_of_n(base, rm, ['b', 'c', 'p', 'g'] * 5, n=8)))   # r's per word and fraction of real fruit
```

| (110 words, prompt = a first letter) | r's per word (the captain's real taste) | real fruit |
|---|---|---|
| best of 1 (= no reward model) | 0.30 | 100% |
| best of 4 | 0.56 | 99% |
| best of 16 | **0.65** | 97% |

No training at all, and the captain is twice as happy — but you pay $n$ times the generation cost for every answer.
RL ([lesson A11](11_rlhf.md)) bakes the preference into the model so a single answer is enough.

## Check yourself

1. The reward model gives `pear` 2.6 and `peach` 0.6. What's the predicted probability that the captain picks `pear`?
2. Why does the reward model read the score at `<EOS>` and not at the first token?

<details><summary>Answers</summary>

1. $\sigma(2.6 - 0.6) = \sigma(2) \approx 0.88$.
2. With the causal mask ([lesson B14](../1_basic/14_masks.md)), a position only sees the tokens up to itself. Only the last one has read the whole word.
</details>

<details><summary>Going deeper: ties, noisy labels, and Elo</summary>

**Ties and noise.** When both words have the same number of r's, the captain flips a coin; real labellers disagree with each other
about 25–35% of the time on hard pairs. Bradley–Terry handles this gracefully: the best it can do on a coin-flip pair is
$r_a = r_b$, i.e. predict 50/50. Real pipelines sometimes let people say "about the same" and drop those pairs, or collect
several opinions per pair.

**Elo.** Chess ratings use the same model: a player rated 400 points higher is expected to win with probability $\frac{1}{1 + 10^{-1}} \approx 0.91$.
That's $\sigma$ with a different scale. Chatbot leaderboards rank LLMs this way, from people's pairwise votes.
</details>

---
[Course map](../../README.md) · Prev: [A09 · Text generation as RL](09_text_generation_as_rl.md) · Next: [A11 · RLHF: reinforcement learning from human feedback](11_rlhf.md)
