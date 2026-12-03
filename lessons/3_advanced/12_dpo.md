# A12 · DPO: preferences without RL

**Track: 🔴 Advanced**

> In one sentence: a bit of algebra shows that the RLHF objective's best policy *is* a reward model in disguise —
> $r = \beta \log \frac{\pi}{\pi_{\text{ref}}}$ — so we can train the policy directly on the preference pairs with a
> Bradley–Terry loss: no reward model, no sampling, no RL loop.

## Before we start: a quick recap

- **The RLHF objective** ([A11](11_rlhf.md)): maximise reward, minus $\beta\,\text{KL}(\pi\,\|\,\pi_{\text{ref}})$ so the policy stays close to the reference.
- **The Bradley–Terry loss** ([A10](10_reward_models.md)): $-\log\sigma(r_{\text{chosen}} - r_{\text{rejected}})$ trains a score from "which is better?" pairs.
- **The log-probability of a whole answer** is the sum of its token log-probabilities ([A09](09_text_generation_as_rl.md)).
- **Why RLHF is heavy:** a reward model, sampling in the training loop, and a careful leash. DPO asks which of those we can remove.

## The idea

RLHF ([lesson A11](11_rlhf.md)) works, but it's a lot of machinery: train a reward model, then keep generating text,
scoring it, and doing RL with a leash. **Direct Preference Optimisation** (Rafailov et al., 2023) asks: can we skip to the end?

The RLHF goal was: high reward, but stay close to $\pi_{\text{ref}}$:

```math
\max_\pi \; \mathbb{E}_{y \sim \pi}\big[ r(y) \big] - \beta\, \text{KL}(\pi \,\|\, \pi_{\text{ref}})
```

This problem has an exact answer (see Going deeper): take the reference model and multiply each answer's probability by $e^{r(y)/\beta}$:

```math
\pi^*(y) = \frac{1}{Z}\, \pi_{\text{ref}}(y)\, e^{r(y) / \beta}
```

Turn it around, and the reward can be read off from the policy:

```math
r(y) = \beta \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \log Z
```

So **every policy defines a reward**: how much more likely it makes an answer than the reference model did. Put that reward into
the Bradley–Terry loss of [lesson A10](10_reward_models.md) — the $\beta \log Z$ is the same for both answers and cancels — and we get a loss on the policy itself:

```math
\text{loss}_{\text{DPO}} = -\log \sigma\Big( \beta \Big[ \underbrace{\log \tfrac{\pi(y_{\text{chosen}})}{\pi_{\text{ref}}(y_{\text{chosen}})}}_{\text{how much the chosen answer gained}} - \underbrace{\log \tfrac{\pi(y_{\text{rejected}})}{\pi_{\text{ref}}(y_{\text{rejected}})}}_{\text{how much the rejected one gained}} \Big] \Big)
```

In words: **make the chosen answer gain more probability than the rejected one**, compared with where they started.
It's supervised learning on the preference pairs. The KL leash is built in, because everything is measured relative to $\pi_{\text{ref}}$.

## By hand

$\beta = 0.5$. At the start $\pi = \pi_{\text{ref}}$, both gains are 0: loss $= -\log \sigma(0) = \ln 2 = 0.69$.

After some training, $\log \pi(\texttt{cherry})$ went **up** by 1 and $\log \pi(\texttt{coconut})$ went **down** by 1:
loss $= -\log \sigma(0.5 \cdot (1 - (-1))) = -\log \sigma(1) = -\log 0.73 = 0.31$.

The log-probabilities of whole words are the sums of token log-probabilities from [lesson A09](09_text_generation_as_rl.md).

## Code

[`modules/rl.py`](../../modules/rl.py) and `train_dpo` in [`models/rl/dpo.py`](../../models/rl/dpo.py), simplified:

```python
import random
import torch
from modules.optim import AdamW
from modules.rl import bradley_terry_loss
from models.rl.common import frozen_copy, sequence_log_probs

def dpo_loss(logp_chosen, logp_rejected, ref_logp_chosen, ref_logp_rejected, beta=0.1):
    reward_chosen = beta * (logp_chosen - ref_logp_chosen)          # the "hidden reward" of each answer
    reward_rejected = beta * (logp_rejected - ref_logp_rejected)
    return bradley_terry_loss(reward_chosen, reward_rejected)

def train_dpo(policy, pairs, steps=100, batch_size=32, lr=1e-4, beta=0.5):
    ref = frozen_copy(policy)
    opt = AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    tok = policy.tokenizer
    for _ in range(steps):
        batch = random.sample(pairs, k=batch_size)                  # (prompt, chosen, rejected)
        chosen, _ = tok.tokenize([c for _, c, _ in batch])
        rejected, _ = tok.tokenize([r for _, _, r in batch])
        with torch.no_grad():
            ref_c, ref_r = sequence_log_probs(ref, chosen, 1), sequence_log_probs(ref, rejected, 1)
        loss = dpo_loss(sequence_log_probs(policy, chosen, 1), sequence_log_probs(policy, rejected, 1), ref_c, ref_r, beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
```

Compare with lesson A11's loop: no `sample`, no reward model. Just a fixed dataset of pairs, like ordinary supervised training.

## Try it

```python
print(dpo_loss(torch.tensor([0.]), torch.tensor([0.]), torch.tensor([0.]), torch.tensor([0.]), beta=0.5))    # ln 2 = 0.69
print(dpo_loss(torch.tensor([1.]), torch.tensor([-1.]), torch.tensor([0.]), torch.tensor([0.]), beta=0.5))   # 0.31

from models.rl.common import load_model
from models.rl.preferences import make_pairs, evaluate

random.seed(0)
policy = load_model()
pairs = make_pairs(policy, 256, seed=0)                  # the captain's choices, collected once
print('before:', evaluate(policy)['r_per_word'])
train_dpo(policy, pairs)
result = evaluate(policy)
print(f"after DPO: r's per word {result['r_per_word']:.2f}, real fruit {result['real_fruit']:.0%}")
```

## Results

The same 256 pairs as the reward model in lesson A10, $\beta = 0.5$, 200 steps, mean of 3 seeds (`python -m models.rl.experiments`):

| | r's per word | real fruit | seconds | samples |
|---|---|---|---|---|
| before | 0.36 | 100% | — | apple berry coconut date fig guava kiwi lime melon orange pear |
| RLHF, β = 1 ([lesson A11](11_rlhf.md)) | 0.64 | 99% | 5.2 + reward model | appr berry cherry date fig grape kiwi lime melon orange pear |
| **DPO**, lr = 1e-4 | **0.68** | 88% | **2.7** | appple berry corry date fig grape kiwi lime meer orange pear |
| DPO, lr = 3e-4 | 0.74 | 70% | 2.8 | apppe berry corry date fig grape kiwi lime meer orange pear |
| DPO, lr = 1e-3 | 0.78 | 63% | 2.6 | apppe berre corry dlum fiwi grape kiwi lime meer orange pear |

DPO matches RLHF's improvement, at half the time and with much less machinery. But notice `corry` and `meer`: DPO invents
more words than RLHF with a short leash (88% vs 99% real fruit), and the higher the learning rate, the more it does. Why: see below.

## Check yourself

1. What's the DPO loss before any training, whatever the pair?
2. DPO never generates text during training. Why might that be a weakness?

<details><summary>Answers</summary>

1. $\ln 2 \approx 0.69$: the policy equals the reference, so both "gains" are 0 and $\sigma(0) = 0.5$.
2. It only learns about answers that appear in the pairs. It can push probability towards answers that were never
   graded at all (like `corry`). RL methods at least write new answers and get them scored — though, as lesson A11 showed,
   that only helps if the reward actually punishes them.
</details>

<details><summary>Going deeper: the derivation, and why DPO invents words</summary>

**Where $\pi^*$ comes from.** Write the objective as a sum over answers $y$:
$\sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)}$. Setting the derivative with respect to each
$\pi(y)$ to zero (with $\sum_y \pi(y) = 1$) gives $\log \pi(y) = \log \pi_{\text{ref}}(y) + r(y)/\beta - \log Z$, i.e. $\pi^* \propto \pi_{\text{ref}}\, e^{r/\beta}$.

**Why DPO invents words.** The loss only cares about the *gap* between chosen and rejected. The easiest way to grow the gap is often to
push the **rejected** answer's probability towards zero. That probability has to go somewhere: some of it lands on the chosen
answer, some on words that appear in **no** pair — like `meer`, a mix of `melon` and r's. Nothing in DPO ever checks those
words. (RLHF does score its own new words, but our reward model likes r's too much to punish `meer` — RLHF with a loose
leash wrote `meer` and `corry` as well, see [lesson A11](11_rlhf.md).) A smaller learning rate, a larger $\beta$, or mixing in a little
supervised loss on the chosen answers all help.

**Relatives.** IPO (a different loss that doesn't push gaps to infinity), KTO (needs only "good" / "bad" labels, not pairs),
and **online / iterative DPO**: generate fresh pairs with the current policy, label them, repeat — bringing back some of RL's exploration.
</details>

---
[Course map](../../README.md) · Prev: [A11 · RLHF: reinforcement learning from human feedback](11_rlhf.md) · Next: [A13 · GRPO and verifiable rewards](13_grpo_and_verifiable_rewards.md)
