# A09 · Text generation as RL

**Track: 🔴 Advanced**

> In one sentence: writing a word is an episode of many actions (one per token) with one reward at the end;
> REINFORCE gives every token of the word the same credit, using the word's log-probability: the **sum** of its tokens' log-probabilities.

## Before we start: a quick recap

- **A language model is a next-token predictor.** At each step it turns scores into a probability for each token with [softmax](../1_basic/08_softmax.md), then samples one ([B18](../1_basic/18_generation.md)).
- **Cross-entropy is $-\log p$ of the right token** ([B09](../1_basic/09_cross_entropy.md)), and training lowers it by following gradients ([B04](../1_basic/04_gradient_descent.md)).
- **REINFORCE** ([I25](../2_intermediate/25_policy_gradient.md)) is the same loss with the model's *own* choice as the target, weighted by an advantage: $-A \log \pi(a)$.
- **RL words** ([I23](../2_intermediate/23_what_is_rl.md)): agent, state, action, policy, episode, reward.

This lesson joins them: one action is a token, one episode is a whole word.

## The idea

Map [lesson I23](../2_intermediate/23_what_is_rl.md)'s words onto our fruit model:

| RL | MyGPT writing a fruit name |
|---|---|
| state | the text so far, e.g. `che` |
| action | the next token (one of 87) |
| policy $\pi$ | the model: softmax over its logits ([lesson B18](../1_basic/18_generation.md)) |
| episode | writing one word, from the prompt until `<EOS>` |
| reward | **one** number for the whole word, at the end — here: 1 if it's a real fruit, 0 if not |

The reward judges the **word**, not each letter. So we need the probability of the whole word. The model picks
token after token, so it's a product, and its log is a **sum** of the log-probabilities the model already computes:

```math
\pi(\text{word}) = \prod_t \pi(\text{token}_t \mid \text{tokens before } t) \qquad
\log \pi(\text{word}) = \sum_t \log \pi(\text{token}_t \mid \text{tokens before } t)
```

Then REINFORCE ([lesson I25](../2_intermediate/25_policy_gradient.md)) works unchanged, with the word as "the action":

```math
\text{loss} = -A \cdot \log \pi(\text{word}) = -A \sum_t \log \pi(\text{token}_t \mid \dots), \qquad A = r - \text{average reward of the batch}
```

Every token of a good word is pushed up by the same amount; every token of a bad word is pushed down.

## By hand

Prompt `k`; the model writes `i` (0.9), `w` (0.8), `i` (0.9), `<EOS>` (0.95):

```math
\log \pi(\texttt{kiwi}) = \ln 0.9 + \ln 0.8 + \ln 0.9 + \ln 0.95 = -0.105 - 0.223 - 0.105 - 0.051 = -0.485
```

so $\pi(\texttt{kiwi}) = e^{-0.485} = 0.62$. Say half the batch was real fruit (baseline 0.5) and `kiwi` is real ($r = 1$): $A = +0.5$,
and the loss $-0.5 \cdot (-0.485)$ pushes all four of those tokens up. A misspelled `kiwy` would get $A = -0.5$ and be pushed down —
including its good `k`, `i`, `w`! Only over many words do the good tokens win: they appear in more good words than bad ones.
This is the **credit assignment** problem: the reward doesn't say *which* token was the mistake.

## Code

`completion_log_probs` in [`models/rl/common.py`](../../models/rl/common.py) and `rl_train` in [`models/rl/rl_text.py`](../../models/rl/rl_text.py), simplified:

```python
import random
import torch
from modules.optim import AdamW
from modules.rl import token_log_probs, reinforce_loss
from models.rl.common import sample, is_fruit, FIRST_LETTERS

def word_log_probs(model, ids, prompt_len):
    """ids [B, T]: prompt + the words the model wrote (padded with 0). Returns log π(word) [B]."""
    logits = model(ids[:, :-1])[:, prompt_len - 1:]     # the prediction for every written token
    targets = ids[:, prompt_len:]                       # the tokens it actually wrote
    mask = (targets != 0).float()                       # padding after <EOS> is not part of the word
    return (token_log_probs(logits, targets) * mask).sum(dim=-1)

def reinforce_text(model, steps=60, batch_size=64, lr=1e-3):
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        prompts = random.choices(FIRST_LETTERS, k=batch_size)
        ids, words = sample(model, prompts)                          # 1. act: write 64 words
        rewards = torch.tensor([is_fruit(w) for w in words])          # 2. get scored
        loss = reinforce_loss(word_log_probs(model, ids, 1), rewards - rewards.mean())   # 3. learn
        opt.zero_grad()
        loss.backward()
        opt.step()
```

`token_log_probs(logits, targets)` picks $\log \pi$ of the chosen token out of the log-softmax: the same line as in
cross-entropy ([lesson B09](../1_basic/09_cross_entropy.md)), without the minus sign.

## Try it

Train a model only half-way (200 steps — it spells about 4 in 10 fruits), then let it practise with RL. It never sees
a correctly spelled fruit during RL: it only gets told "real fruit" or "not a fruit" about its own attempts.

```python
from models.example.train import train

def spelling(model):
    torch.manual_seed(1)
    _, words = sample(model, FIRST_LETTERS * 10)
    return sum(map(is_fruit, words)) / len(words)

random.seed(0)
model = train(steps=200, save_dir=None, verbose=False, eval_every=0)
print('before RL:', spelling(model))                # about 0.4
reinforce_text(model, steps=60)
print('after RL: ', spelling(model))                # clearly higher
```

With 150 RL steps (`python -m models.rl.experiments`, mean of 3 seeds) spelling goes from **0.37 to 0.88**.

## Check yourself

1. The model writes `banana`. How many terms are in $\log \pi(\text{word})$ if the prompt is `b`?
2. Why do we mask out the padding tokens?

<details><summary>Answers</summary>

1. Six: `a`, `n`, `a`, `n`, `a` and `<EOS>`. The prompt `b` was given, not chosen, so it isn't part of the action.
2. After `<EOS>` the word is finished; the padding was added by us, not chosen by the model. Counting it would reward or
   punish "choices" that never happened.
</details>

<details><summary>Going deeper: returns, discounting and critics</summary>

In general an episode can have rewards along the way: $r_1, r_2, \dots, r_T$. An action at step $t$ can only influence rewards
that come **after** it, so it gets credit for the **return** from $t$ on, often with a **discount** $\gamma \le 1$ that makes
far-away rewards count less:

```math
G_t = r_t + \gamma\, r_{t+1} + \gamma^2\, r_{t+2} + \dots = r_t + \gamma\, G_{t+1}
```

```python
from modules.rl import discounted_returns
print(discounted_returns(torch.tensor([0., 0., 0., 1.]), gamma=1.0))   # [1, 1, 1, 1]: our case, every token equal credit
print(discounted_returns(torch.tensor([0., 0., 0., 1.]), gamma=0.9))   # [0.729, 0.81, 0.9, 1]
```

**Critics.** A batch average is a crude baseline: some prompts are just easier than others. **Actor-critic** methods train a
second network, the **critic** or **value model**, to predict the expected return from each state, and use
$A_t = G_t - V(\text{state}_t)$. That's what PPO-based RLHF does ([lesson A11](11_rlhf.md)); GRPO ([lesson A13](13_grpo_and_verifiable_rewards.md))
avoids the critic by comparing several answers to the same prompt instead.
</details>

---
[Course map](../../README.md) · Prev: [A08 · CLIP: text and images in the same space](08_clip_embeddings.md) · Next: [A10 · Reward models: learning from preferences](10_reward_models.md)
