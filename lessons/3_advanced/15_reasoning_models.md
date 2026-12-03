# A15 · Reasoning models: thinking tokens, many tries, and RL on checkable answers

**Track: 🔴 Advanced**

> In one sentence: a transformer spends a fixed amount of computation per token, so a problem with many sequential steps needs the model to **write the steps down**; reasoning models are trained, with reinforcement learning on answers a program can check,
> to write long, useful "thinking" before the answer, and they can spend even more compute at test time by trying many times.

## Before we start: a quick recap

- **Verifiable rewards and GRPO** ([A13](13_grpo_and_verifiable_rewards.md)): sample a group of answers, score each with a checker, and make the ones that beat their group's average more likely.
- **Supervised fine-tuning** ([I18](../2_intermediate/18_instruction_tuning.md)): imitate worked examples with the usual next-token loss. Copying a *teacher's* answers is **distillation**.
- **Sampling and temperature** ([B19](../1_basic/19_temperature.md)): at temperature 1 the same prompt gives different answers each time; greedy decoding always gives the most likely one.
- **Cost of long outputs** ([I13](../2_intermediate/13_kv_cache.md)): every extra token is another forward pass, with a longer cache to read. Thinking is not free.
- **RoPE** ([I15](../2_intermediate/15_rope.md)): our toy uses it, since the "look back a fixed distance" pattern of the task is a relative one.

## The idea

**1. Why write the steps down.** A transformer with $L$ layers does a fixed amount of work before it must output the next token, whatever the question. If the answer needs more sequential steps than the layers can hold,
no amount of training lets it answer *directly*. But every generated token is a fresh pass, and the token is **read back** by later passes. Writing "3+4=2" turns one hard step into small steps that each fit in a pass: the text is working memory.
This is chain of thought. A *reasoning model* is one trained to do it at length: to plan, check, backtrack and retry.

**2. Test-time scaling.** More compute at answer time means a better answer, in two ways: **longer** thinking (more steps, more checking), and **more tries**: sample $k$ answers and pick one.
Two ways to judge $k$ tries: **pass@k** (is *any* try right? the ceiling, if you had a perfect checker or judge) and **majority vote@k** (the most common answer; no checker needed, known as *self-consistency*).

**3. R1-style training.** Take a model that is already *sometimes* right and apply GRPO with a checkable reward (the final answer is correct, plus a format reward for putting the thinking in the right place). DeepSeek-R1-Zero (2025) did exactly this, from a pre-trained model with no thinking examples, and its answers grew longer
and began to include checking and reconsidering. The released R1 added a small "cold start" set of thinking examples and further rounds (SFT on its own best answers, then RL again), and smaller models were **distilled** from R1's output with plain SFT (hundreds of thousands of samples).

**4. What RL really changes.** If the base model already finds the right answer *sometimes*, RL makes that the **usual** behaviour: pass@1 climbs towards the base model's pass@k. Whether it also unlocks answers the base never produces is debated; the toy below shows only the first.

## By hand

**pass@k.** Draw $n$ tries for a problem, $c$ of them right. The chance that $k$ tries chosen from them contain at least one right one is $1 - \binom{n-c}{k} / \binom{n}{k}$. With $n = 5$, $c = 2$:

- $k = 1$: $1 - 3/5 = 0.4$ (just the success rate);
- $k = 2$: $1 - \binom{3}{2}/\binom{5}{2} = 1 - 3/10 = 0.7$;
- $k = 4$: $1 - 0 = 1$ (any 4 of 5 contain a right try).

**Majority vote.** Five tries end in $3, 1, 3, 2, 3$: the vote is **3**. It is right even though two tries were wrong, provided the right answer is the most common one. A wrong answer is usually *spread* over many values and the right one is a single value, which is why voting works.

## Code

[`models/rl/reasoning.py`](../../models/rl/reasoning.py). The task: add five digits (0 to 4, wrapping around: $3 + 4 = 2$). Two ways to answer:

```
direct     3+4+2+4+1=4                               one step, the whole sum in one forward pass
thinking   3+4+2+4+1=3+4=2,2+2=4,4+4=3,3+1=4         one small sum per step; the answer is the last digit
```

The reward is checkable by anyone: is the last digit right? (We use the repo's ModernGPT with RoPE, and a small tokenizer, since our usual one has no digits.)

```python
import torch
from models.rl.reasoning import (new_model, sft, accuracy, reward, solution, many_tries, grpo, distill,
                                 sampled_accuracy, pass_at_k, majority_vote)

print(solution([3, 4, 2, 4, 1], thinking=True))             # 3+4=2,2+2=4,4+4=3,3+1=4
print(reward(['3+4+2+4+1=4', '3+4+2+4+1=3']))               # [1., 0.]

print(pass_at_k(5, 2, 1), pass_at_k(5, 2, 2), pass_at_k(5, 2, 4))      # 0.4  0.7  1.0
print(majority_vote(['a=3', 'a=1', 'a=3', 'a=2', 'a=3']))               # 3
```

## Try it

**Step 1: thinking against direct answers.** Same model, same data, same number of steps; the only difference is whether the solution contains the steps.

```python
torch.manual_seed(0)
thinker, guesser = new_model(0), new_model(0)
sft(thinker, steps=1000, thinking=True)
sft(guesser, steps=1000, thinking=False)
print('thinking:', accuracy(thinker), ' direct:', accuracy(guesser))          # 1.0 and about 0.2 (chance is 0.2)
```

| (3 seeds, greedy accuracy) | |
|---|---|
| writes the steps, 1000 training steps | **100%** |
| answers directly, 1000 training steps | 19% |
| answers directly, **4000** training steps | 20% |

Chance is 20%. The direct model never gets off the floor, however long it trains: adding five numbers is too deep for one pass of this small network, and the loss never moves. The thinking model needs only the one-step addition table and a way to look back.

**Step 2: many tries.** Now a model that is *right in principle but sloppy*: trained on solutions where each step has a 15% chance of being written wrong, as if copied from a careless teacher. Its most likely step is the right one, so greedy decoding is perfect, but sampling at temperature 1 sometimes slips.

```python
base = new_model(0)
sft(base, steps=1500, thinking=True, noise=0.15)
print('greedy accuracy:', accuracy(base))                                 # 1.0
print(many_tries(base))                                                    # pass@k and majority@k for k = 1, 4, 16
```

**Step 3: RL on the checker, with GRPO** ([A13](13_grpo_and_verifiable_rewards.md)): groups of 8 samples per problem, reward 1 if the final digit is right. 100 steps.

```python
import copy
tuned = copy.deepcopy(base)
grpo(tuned, steps=100)
print(many_tries(tuned))
```

3 seeds (`python -m models.rl.reasoning`), sampling at temperature 1 over 100 new problems, 16 tries each:

| | pass@1 | pass@4 | pass@16 | majority@4 | majority@16 |
|---|---|---|---|---|---|
| before RL | 63% | 98% | 100% | 81% | 99% |
| after GRPO | **96%** | 100% | 100% | 100% | 100% |

- **More tries help a lot:** the same model goes from 63% (one try) to 98% (best of 4) with a perfect checker, and 81% (4 votes) to 99% (16 votes) by majority vote alone, which needs no checker. This is test-time scaling at 4× to 16× the cost.
- **RL moved pass@1 to the top of the table** (63% to 96%) and left pass@16 where it was (it was already 100%). It made the right behaviour *normal* instead of *possible*. That is the "sharpening" picture: RL turned a ceiling the model reached with 16 tries into something it reaches in one.
  It could not add what the base never produced, and here the base could already do it. Tasks where the base *never* succeeds give RL nothing to reinforce (all advantages are 0, see A13), which is why R1-style training starts from a strong pre-trained model, or from a little SFT.

**Step 4: distillation.** A second, equally sloppy model (56% at one try) can be improved in two ways: with its own RL, or by imitating the tuned model's *correct* written solutions (SFT on 3000 sampled solutions, filtered by the checker):

```python
student = new_model(100)
sft(student, steps=1500, thinking=True, noise=0.15, seed=100)
print('before:', sampled_accuracy(student))
distilled = distill(copy.deepcopy(student), tuned)
print('distilled from the RL model:', sampled_accuracy(distilled))
own = copy.deepcopy(student)
grpo(own)
print('its own RL:', sampled_accuracy(own))
```

| student | accuracy of one sampled try |
|---|---|
| before | 56% |
| **distilled** from the RL model (SFT on its correct solutions) | **99%** |
| its own RL (same recipe as the teacher) | 95% |

Distillation is cheap and reliable *when a good teacher exists*: it is plain SFT and needs no RL loop. RL needs no teacher, only a checker. In practice you do both: RL to build the strongest model, distillation to pass its skill to smaller ones.

## Check yourself

1. The direct model got 20% after 4000 steps, the same as after 1000. Would a bigger model do better?

<details><summary>Answer</summary>

Probably, up to a point: more layers means more sequential steps per token. But the problem grows too (10 terms instead of 5), and writing the steps scales to any length with the same small model. Thinking trades *tokens* for *depth*.
</details>

2. Majority vote@16 reached 98% without a checker. When would it fail?

<details><summary>Answer</summary>

When wrong answers agree with each other: a systematic mistake (a wrong rule the model really believes) gives the same wrong answer in most tries, and the vote makes it *more* confident, not less. Voting fixes random slips, not misconceptions.
</details>

3. Why is RL for reasoning built on a reward that checks only the final answer, and not on every step?

<details><summary>Answer</summary>

Checking steps needs a judge of the steps (a *process* reward model), which is expensive, imperfect, and can be exploited like any reward model (A10). A final-answer checker cannot be flattered. The price is that the signal is sparse: a long chain that ends wrong gives no hint about *which* step was bad.
</details>

<details><summary>Going deeper</summary>

- **What we left out.** Real reasoning models also learn to **allocate** thinking: short for easy questions, long for hard ones, and RL lengthens the answers because longer thinking raises the chance of a correct final answer. Our toy has a fixed number of steps, so there is no length to learn.
- **Length is not the goal.** Models can also learn to ramble, and rewards often include a length or format term. More thinking helps only while it is useful.
- **Is it new ability or sharper old ability?** Our toy shows sharpening; for real models, studies that compare pass@k at large $k$ find that the base model often catches up with the RL model, which suggests RL mostly reshapes what the base can already do. The question is still open and depends on the task and model.
- **Process rewards and search:** instead of one long chain, search over many partial chains with a step-level scorer (tree search, best-of-N with a reward model). More machinery, and more ways to be fooled by the scorer.
- **Origin:** DeepSeek-AI, 2025, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*; Wei et al., 2022, *Chain-of-Thought Prompting*; Wang et al., 2022, *Self-Consistency*.
</details>

---
[Course map](../../README.md) · Prev: [A14 · DPO and its relatives: IPO, SimPO, and likelihood displacement](14_dpo_variants.md) · Next: [A16 · Induction heads: how a transformer learns to copy](16_induction_heads.md)
