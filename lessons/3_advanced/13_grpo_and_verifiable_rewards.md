# A13 · GRPO and verifiable rewards

**Track: 🔴 Advanced**

> In one sentence: when a program can **check** the answer (is the maths right? do the tests pass? is it a real fruit?), use that
> as the reward; and instead of a critic, compare each answer with the **other answers to the same question** —
> that's GRPO, the recipe behind "reasoning" models.

## Before we start: a quick recap

- **A baseline** makes REINFORCE far less noisy ([I25](../2_intermediate/25_policy_gradient.md)); in PPO-style RLHF it is a learned critic ([A11](11_rlhf.md)).
- **Reward models are guesses**, and RL exploits their blind spots ([A10](10_reward_models.md), [A11](11_rlhf.md)); DPO ([A12](12_dpo.md)) removes the RL loop, and never tries new answers.
- **Exploration** ([I24](../2_intermediate/24_bandits.md)): RL only learns from answers the model actually tries.
- **The KL leash** ([A11](11_rlhf.md)) keeps the policy near its reference model.

## The idea

### Verifiable rewards

Reward models ([lesson A10](10_reward_models.md)) are guesses, and RL finds their blind spots ([lesson A11](11_rlhf.md)). But for many tasks
we don't need a guess — we can **check**:

| task | the checker |
|---|---|
| maths problem | compare the final number with the known answer |
| programming | run the unit tests |
| our toy | is the word in the list of fruits? |

This is **RL with verifiable rewards (RLVR)**. The reward can't be flattered or confused, so we can run much more RL without
the model drifting into nonsense. Models trained this way (e.g. DeepSeek-R1, 2025) learned on their own to write long chains of reasoning,
check their work and try again — because that's what led to more correct final answers.

### GRPO: the group is the baseline

A baseline makes REINFORCE far less noisy ([lesson I25](../2_intermediate/25_policy_gradient.md)). PPO-style RLHF uses a whole second network, the critic,
as the baseline. **Group Relative Policy Optimisation** (Shao et al., 2024) is simpler: for each question, sample a **group** of $G$
answers, and compare each answer with its own group:

```math
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}
```

"Was this answer better than what I usually write *for this question*?" A hard question where the model is right 1 time in 8
gives that one success a big advantage; an easy one where it's right 7 times in 8 punishes the one failure.

## By hand

Prompt `gr`, a group of $G = 4$ answers: `grape` ✓, `grale` ✗, `grrpe` ✗, `grape` ✓. Rewards $[1, 0, 0, 1]$, mean 0.5, std 0.577:

```math
A = \frac{[1, 0, 0, 1] - 0.5}{0.577} = [+0.87, -0.87, -0.87, +0.87]
```

Now a prompt the model already masters: 4 × `kiwi` ✓, rewards $[1, 1, 1, 1]$. Every advantage is **0**: nothing to learn here.
Same for a prompt it always fails. GRPO learns from questions at the **edge** of what the model can do.

## Code

[`modules/rl.py`](../../modules/rl.py) and the `group_size` option of `rl_train` in [`models/rl/rl_text.py`](../../models/rl/rl_text.py), simplified:

```python
import random
import torch
from modules.optim import AdamW
from modules.rl import reinforce_loss
from models.rl.common import sample, completion_log_probs, is_fruit
from models.example.train import PROMPTS                 # 'ap', 'ba', 'be', 'ch', ... (two letters)

def group_advantages(rewards):                           # [questions, G]
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + 1e-6)

def grpo(model, steps=60, questions=8, group_size=8, lr=1e-3):
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        prompts = [p for p in random.sample(PROMPTS, k=questions) for _ in range(group_size)]   # each one G times
        ids, words = sample(model, prompts)
        rewards = torch.tensor([is_fruit(w) for w in words])               # the checker
        advantages = group_advantages(rewards.view(questions, group_size)).view(-1)
        token_lp, _, _ = completion_log_probs(model, ids, prompt_len=2)
        loss = reinforce_loss(token_lp.sum(dim=-1), advantages)
        opt.zero_grad()
        loss.backward()
        opt.step()
```

## Try it

The by-hand groups:

```python
print(group_advantages(torch.tensor([[1., 0., 0., 1.], [1., 1., 1., 1.]])))   # [.87, -.87, -.87, .87] and [0, 0, 0, 0]
```

A half-trained model ([lesson A09](09_text_generation_as_rl.md)) practises spelling with GRPO:

```python
from models.example.train import train

def spelling(model):
    torch.manual_seed(1)
    _, words = sample(model, PROMPTS * 10)
    return sum(map(is_fruit, words)) / len(words)

random.seed(0)
model = train(steps=200, save_dir=None, verbose=False, eval_every=0)
print('before:', spelling(model))
grpo(model)
print('after GRPO:', spelling(model))
```

## Results

150 steps, 64 words per step, mean of 3 seeds (`python -m models.rl.experiments`):

![REINFORCE vs GRPO](../figures/36_grpo.png)

| | real fruit names (prompt = 2 letters) | KL per word from the start |
|---|---|---|
| before | 0.38 | 0 |
| REINFORCE, batch-average baseline ([lesson A09](09_text_generation_as_rl.md)) | 0.82 | 0.93 |
| GRPO, groups of 8 | 0.81 | 0.82 |
| GRPO + KL leash ($\beta = 0.05$) | **0.83** | **0.69** |

An honest result: on our toy, GRPO and plain REINFORCE do equally well. Our prompts are all about equally hard, so the batch
average is already a decent baseline. The group baseline pays off when questions differ a lot in difficulty (an easy sum vs an
olympiad problem): then "better than average *for this question*" is much more informative than "better than average overall".
With a verifiable reward there's no reward model to hack, so a small $\beta$ suffices.

## Check yourself

1. A group of 8 answers are all wrong. What does GRPO learn from this question?
2. Why are verifiable rewards harder to hack than a reward model?

<details><summary>Answers</summary>

1. Nothing: all rewards are equal, so every advantage is 0. (This is why RLVR datasets are filtered to questions the model can
   *sometimes* solve.)
2. A reward model is a learned approximation with blind spots; a checker computes the actual thing we care about. (Not
   perfectly unhackable, though: a model can learn to game weak unit tests, or print an answer in a format the checker misreads.)
</details>

<details><summary>Going deeper: the full GRPO objective, and reasoning models</summary>

The real GRPO loss is PPO's clipped objective ([lesson A11](11_rlhf.md)) with group advantages, averaged over the tokens of each answer,
plus a KL term to the reference model:

```math
\text{loss} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t} \Big[ \min\big( \rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1 \pm \epsilon) A_i \big) - \beta\, \text{KL}_t \Big]
```

**Reasoning models.** In RLVR for maths, only the final answer is checked; the model is free to write anything before it.
With enough RL, models discovered that writing out steps, checking them, and backtracking ("wait, that's wrong…") leads to more
correct answers — so those behaviours got reinforced, and answers grew longer. Nobody wrote demonstrations of that reasoning:
it was found by exploration and rewarded by a checker.

**pass@k.** RL mostly makes the model *more reliably* produce answers it could already sometimes produce (pass@1 goes up), more than
it teaches truly new ones — which is why a decent pretrained and SFT model comes first.
</details>

---
[Course map](../../README.md) · Prev: [A12 · DPO: preferences without RL](12_dpo.md) · Next: [A14 · DPO and its relatives: IPO, SimPO, and likelihood displacement](14_dpo_variants.md)
