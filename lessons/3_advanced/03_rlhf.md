# A03 · RLHF: reinforcement learning from human feedback

**Track: 🔴 Advanced**

> In one sentence: use the reward model as the environment and train the language model with RL to get high rewards —
> but keep it on a **leash** (a KL penalty) so it stays close to the model it started as, or it will learn to fool the reward model.

## Before we start: a quick recap

- **The RL loop** ([I13](../2_intermediate/13_policy_gradient.md), [A01](01_text_generation_as_rl.md)): sample answers, score them, make high-advantage answers more likely, with a baseline to cut the noise.
- **A reward model** ([A02](02_reward_models.md)) turns people's choices into a score $r(y)$, and it is only reliable near answers it has seen.
- **SFT** ([I14](../2_intermediate/14_instruction_tuning.md)) gives us the starting model, which we freeze as the *reference* $\pi_{\text{ref}}$.
- **KL divergence** measures how far one probability distribution has moved from another, $\sum p \log \frac{p}{q}$. It is 0 when they are equal.

## The idea

We have every piece:

```mermaid
flowchart LR
    P["pretrained model<br/>(lesson I08)"] --> S["SFT model<br/>(lesson I14)"]
    S --> W["writes pairs of answers"] --> H["people choose<br/>(Captain Arr)"] --> R["reward model<br/>(lesson A02)"]
    S --> RL["RL: policy writes, reward model scores,<br/>REINFORCE / PPO updates (lesson A01)"]
    R --> RL
    RL --> F["RLHF model"]
```

(Our fruit model already writes the right *kind* of answer — a fruit name — so it plays the role of the SFT model.)

The obvious plan: RL with the reward model's score as the reward. Let's see what happens.

### Reward hacking

The reward model is only a **guess** of what the captain likes, and [lesson A02](02_reward_models.md) showed it gives high scores
to things it never saw, like `rrrrrr`. RL is a very good searcher. It finds those blind spots:

| after 200 RL steps, no leash | the policy writes |
|---|---|
| reward model score | goes up and up |
| real fruit names | **15%** |
| examples | `angryyirryryr berry cogryyyrrryrr figryr greryyyryryrr` |

The reward model loves these; the captain wanted *fruit*. This is **reward hacking** (or Goodhart's law: "when a measure becomes a target,
it ceases to be a good measure"). Real LLMs do the same: overly long answers, flattering the user, confident-sounding nonsense —
whatever the reward model over-rates.

### The leash: a KL penalty

Fix: reward the policy for high scores, but **charge** it for moving away from the original model $\pi_{\text{ref}}$ (a frozen copy):

```math
\text{maximise} \quad \mathbb{E}\big[ r(\text{word}) \big] \; - \; \beta \cdot \text{KL}(\pi \,\|\, \pi_{\text{ref}})
```

The **KL divergence** measures how different two probability distributions are — 0 if identical, larger the further apart:

```math
\text{KL}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i}
```

We compute it at every token of every word the policy wrote, between the policy's and the reference model's next-token
distributions, and add the sum to the loss. $\beta$ sets the leash's length: large $\beta$ = short leash.

## By hand

Two possible tokens. The reference model says $q = [0.5, 0.5]$; after some RL the policy says $p = [0.9, 0.1]$:

```math
\text{KL}(p \,\|\, q) = 0.9 \ln \frac{0.9}{0.5} + 0.1 \ln \frac{0.1}{0.5} = 0.9 \cdot 0.588 + 0.1 \cdot (-1.609) = 0.368
```

Back at $p = q$ it would be exactly 0. Summed over a 6-token word, a policy that drifted this much would pay $\beta \cdot 6 \cdot 0.368$.

## Code

[`modules/rl.py`](../../modules/rl.py) and `rl_train` in [`models/rl/rl_text.py`](../../models/rl/rl_text.py), simplified — it's lesson A01's loop plus the leash:

```python
import random
import torch
from modules.function import log_softmax
from modules.optim import AdamW
from modules.rl import reinforce_loss
from models.rl.common import sample, completion_log_probs, frozen_copy, FIRST_LETTERS

def kl_divergence(logits_p, logits_q):
    log_p, log_q = log_softmax(logits_p), log_softmax(logits_q)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)

def rlhf(policy, reward_model, beta, steps=60, batch_size=64, lr=1e-3):
    ref = frozen_copy(policy)                                      # π_ref: never trains
    opt = AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        ids, words = sample(policy, random.choices(FIRST_LETTERS, k=batch_size))        # 1. write
        rewards = reward_model.score(words).detach()                                    # 2. get scored
        token_lp, logits, mask = completion_log_probs(policy, ids, prompt_len=1)
        with torch.no_grad():
            ref_logits = ref(ids[:, :-1])                          # what π_ref would have predicted
        kl = (kl_divergence(logits, ref_logits) * mask).sum(dim=-1).mean()             # per word
        loss = reinforce_loss(token_lp.sum(dim=-1), rewards - rewards.mean()) + beta * kl   # 3. learn, on a leash
        opt.zero_grad()
        loss.backward()
        opt.step()
```

## Try it

The by-hand KL:

```python
print(kl_divergence(torch.log(torch.tensor([0.9, 0.1])), torch.log(torch.tensor([0.5, 0.5]))))   # 0.368
```

Train a reward model ([lesson A02](02_reward_models.md)), then run RL without and with a leash:

```python
from models.rl.common import load_model
from models.rl.preferences import make_pairs, evaluate
from models.rl.reward_model import train_reward_model

torch.manual_seed(0)
random.seed(0)
base = load_model()
rm = train_reward_model(base, make_pairs(base, 128, seed=0), steps=100)
for beta in (0.0, 1.0):
    policy = load_model()
    rlhf(policy, rm, beta=beta)
    result = evaluate(policy)                    # Captain Arr's real score, and the fraction of real fruit
    print(f"β = {beta}: r's per word {result['r_per_word']:.2f}, real fruit {result['real_fruit']:.0%}, {result['words']}")
```

## Results

200 RL steps, mean of 3 seeds (`python -m models.rl.experiments`). The captain's true score is the number of r's in **real** fruit names he gets:

![RLHF results](../figures/34_rlhf.png)

| | r's per word | real fruit | KL per word | samples (prompts a, b, c, d, f, g, k, l, m, o, p) |
|---|---|---|---|---|
| before RL | 0.36 | 100% | 0 | apple berry coconut date fig guava kiwi lime melon orange pear |
| β = 0 (no leash) | 3.35 | 15% | 45.9 | angryyirryryr berry cogryyyrrryrr drery figryr greryyyryryrr … |
| β = 0.05 | 1.59 | 32% | 11.9 | arary berry corry dear fyor grape kyor lyrr merry orar pear |
| β = 0.2 | 1.24 | 45% | 7.7 | aorry berry corry daor fier grape kiwi lyrr meer orany pear |
| β = 1 | **0.64** | **99%** | 0.4 | appr berry **cherry** date fig **grape** kiwi lime melon orange **pear** |

With a short leash, the model keeps writing real fruit and simply prefers the r-rich ones (berry, cherry, grape, pear, orange):
the r's per word almost double, which is exactly what the captain wanted. Without a leash the reward model's score keeps rising
while the captain gets garbage. **Choosing $\beta$ is choosing how much you trust your reward model.**

## Check yourself

1. Why does the KL penalty use a *frozen copy* of the starting model, not the policy's previous step?
2. With $\beta$ very large, what does RLHF do?

<details><summary>Answers</summary>

1. The leash should tie the policy to a known-good place: the model whose outputs we checked and whose outputs the
   reward model was trained on. A leash to the previous step would only limit the *speed* of drifting, not how far it drifts in total.
2. Almost nothing: any change costs more than it earns, so the policy stays (nearly) the reference model.
</details>

<details><summary>Going deeper: PPO, value models, and the real recipe</summary>

**PPO.** Generating text is expensive, so real RLHF reuses each batch of samples for several gradient steps. But after the
first step, the samples come from an *older* policy, and big steps can wreck the model. **PPO** (Proximal Policy Optimisation,
Schulman et al. 2017) weights each sample by the probability ratio $\rho = \pi_{\text{new}}(a) / \pi_{\text{old}}(a)$, and **clips** it:
once $\rho$ has moved past $1 \pm \epsilon$ (e.g. 0.2) in the direction the advantage wants, the objective gives no further reward, so the
gradient stops pushing. (It's a brake, not a wall: a big optimizer step can still overshoot, so real setups also watch the KL.)

```math
\text{loss} = -\min\big( \rho A,\; \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon)\, A \big)
```

By hand: old probability 0.5, new 1.0 ($\rho = 2$), $A = +1$: the gain is capped at $1.2 \cdot 1$, so no gradient pushes it further.

```python
from modules.rl import ppo_clip_loss
old, new = torch.log(torch.tensor([0.5])), torch.log(torch.tensor([1.0]))
print(ppo_clip_loss(new, old, torch.tensor([1.0])))          # -1.2: the gain stops at ratio 1.2
```

**Value model.** InstructGPT-style RLHF (Ouyang et al. 2022) uses PPO with a **critic** ([lesson A01](01_text_generation_as_rl.md))
to estimate the advantage per token, and puts the KL into the reward ($r - \beta \log \frac{\pi}{\pi_{\text{ref}}}$ per token) instead
of into the loss. That's four big models in memory at once: policy, reference, reward model, critic. The next two lessons drop
some of them: DPO drops the reward model *and* the RL loop ([A04](04_dpo.md)); GRPO drops the critic ([A05](05_grpo_and_verifiable_rewards.md)).
</details>

---
[Course map](../../README.md) · Prev: [A02 · Reward models: learning from preferences](02_reward_models.md) · Next: [A04 · DPO: preferences without RL](04_dpo.md)
