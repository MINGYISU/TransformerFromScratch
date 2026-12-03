# I23 · What is reinforcement learning?

**Track: 🟡 Intermediate**

> In one sentence: when nobody can tell the model the right answer, let it **try**, give its attempt a **score**,
> and make high-scoring attempts more likely.

## The idea

Everything so far was **supervised learning**: for every input we had the correct answer (the next letter),
and cross-entropy pulled the model towards it.

But often there is no single correct answer to copy — only a judgement *after* you've acted:

- a game: nobody tells you the right move, but in the end you win or lose;
- a chatbot: there are thousands of good replies, and people can only say which one they *like better*;
- a maths problem: we can't write down "the right way to think", but we can check the final answer.

**Reinforcement learning (RL)** learns from that kind of signal. It's a loop:

```mermaid
flowchart LR
    A["agent<br/>(the model)"] -- "action<br/>(e.g. next token)" --> E["environment<br/>(the world, a judge)"]
    E -- "reward<br/>(a number: how good)" --> A
    E -- "new state<br/>(what the agent sees now)" --> A
```

| Word | Meaning | For an LLM |
|---|---|---|
| **state** | what the agent sees right now | the text so far |
| **action** | one choice the agent makes | the next token |
| **policy** $\pi$ | the agent's rule for choosing: a probability for every action | the LLM itself: softmax over the vocabulary |
| **reward** $r$ | a number from the environment: how good was that? | a score for the finished answer |
| **episode** | one attempt from start to end | writing one whole answer |

The goal: a policy that gets as much reward as possible **on average**.

### Supervised learning vs reinforcement learning

| | supervised (everything so far) | reinforcement learning |
|---|---|---|
| the teacher says | "the answer is *p*" | "that was worth 0.7" |
| the data | fixed, made by people | made by the model itself, while it learns |
| after a mistake | we know what it should have done | we only know it wasn't great |
| the hard part | — | **exploring**: you only learn about actions you actually try |

## By hand: three slot machines

The smallest RL problem. Three slot machines each pay 1 coin with a probability you **don't know**: 0.3, 0.5 and 0.7.
Each turn you pick one machine (action) and get 0 or 1 coin (reward). There's no state; every turn looks the same.

A policy is just three probabilities. Like an LLM, we make them with a softmax over learnable scores
([lesson B08](../1_basic/08_softmax.md)). With all scores 0, the policy is $\frac13, \frac13, \frac13$, and on average you win

```math
\mathbb{E}[r] = \sum_a \pi(a) \, p_{\text{win}}(a) = \tfrac13 \cdot 0.3 + \tfrac13 \cdot 0.5 + \tfrac13 \cdot 0.7 = 0.5 \text{ coins per pull}
```

The best possible policy always plays machine 2 and wins 0.7 per pull. Learning means getting from 0.5 to 0.7,
**without ever being told** which machine is best.

## Code

The slot machines live in [`models/rl/bandit.py`](../../models/rl/bandit.py) ("bandit" is RL slang for a slot machine), simplified:

```python
import random
import torch
from modules.function import softmax

class Bandit:
    def __init__(self, payout_probs=(0.3, 0.5, 0.7), seed=0):
        self.payout_probs = payout_probs              # hidden from the player!
        self.rng = random.Random(seed)

    def pull(self, action):                           # the environment: action in, reward out
        return 1.0 if self.rng.random() < self.payout_probs[action] else 0.0

scores = torch.zeros(3)                               # the policy's learnable scores (not learning yet)
policy = softmax(scores)                              # [1/3, 1/3, 1/3]
```

## Try it

Play 1000 turns with this policy (it doesn't learn yet) and compare with the expected value 0.5:

```python
torch.manual_seed(0)
bandit = Bandit()
total = 0.0
for turn in range(1000):
    action = torch.multinomial(policy, num_samples=1).item()   # the agent picks
    total += bandit.pull(action)                               # the environment pays
print(policy.tolist(), total / 1000)                           # about 0.5 coins per pull
```

The next two lessons teach the agent to do better: first by keeping score of each machine ([I24](24_bandits.md)),
then by changing the policy's scores with gradients — the way an LLM learns ([I25](25_policy_gradient.md)).

## Check yourself

1. Why can't we train the slot-machine player with cross-entropy, like our GPT?
2. In a game of chess, what is the state, the action, the reward and the episode?

<details><summary>Answers</summary>

1. Cross-entropy needs the **correct** action as a target. Here nobody knows which machine is best — we only see coins.
2. State: the board. Action: one move. Reward: +1 for a win, −1 for a loss, 0 for every move before that. Episode: one game.
</details>

<details><summary>Going deeper: the general picture (Markov decision processes)</summary>

In general the state changes after each action: a state $s_t$, an action $a_t \sim \pi(\cdot \mid s_t)$, a reward $r_t$ and a
new state $s_{t+1}$. This is called a **Markov decision process**. "Markov" means the next state depends only on the current
state and action, not on the whole history — true for an LLM if the state is *the whole text so far*.

The goal is to maximise the expected **return**, the sum of rewards over an episode:

```math
J(\pi) = \mathbb{E}_{\pi} \Big[ \sum_{t} r_t \Big]
```

Slot machines are the special case with one state and episodes of length 1. Text generation ([lesson A09](../3_advanced/09_text_generation_as_rl.md))
is the case where the reward usually comes only at the very end.
</details>

---
[Course map](../../README.md) · Prev: [I22 · Contrastive learning (InfoNCE)](22_contrastive_learning.md) · Next: [I24 · Bandits: learning from rewards](24_bandits.md)
