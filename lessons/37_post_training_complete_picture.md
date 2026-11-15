# 37 · Post-training, the complete picture

**Level: 🟡 Intermediate**

> In one sentence: a chat assistant is a pretrained next-token predictor, taught the *format* of answering with SFT, then
> taught *which answers are better* with preferences (RLHF or DPO) and with checkable rewards (RLVR) — and every step is
> one of the small ideas in lessons 28–36.

## The pipeline

```mermaid
flowchart TB
    D["lots of text"] --> PT["1 · pretraining<br/>next-token prediction<br/>(lessons 23-25)"]
    PT --> SFT["2 · SFT / instruction tuning<br/>demonstrations, grade only the answer<br/>(lesson 32)"]
    SFT --> PAIRS["people compare pairs of answers<br/>(lesson 33)"]
    PAIRS --> RM["reward model<br/>Bradley-Terry"]
    RM --> RLHF["3a · RLHF<br/>policy gradient + KL leash<br/>(lessons 30, 31, 34)"]
    PAIRS --> DPO["3b · DPO<br/>loss directly on the pairs<br/>(lesson 35)"]
    SFT --> RLVR["3c · RL with verifiable rewards<br/>GRPO, a checker as the reward<br/>(lesson 36)"]
    RLHF --> A["assistant"]
    DPO --> A
    RLVR --> A
```

Real models usually do several of the stage-3 boxes, one after the other or mixed.

| stage | data | loss | what it teaches | our toy (`python -m models.rl.experiments`) |
|---|---|---|---|---|
| pretraining | raw text | cross-entropy on every token | language, facts | spells 20 fruit names |
| SFT | instruction → answer, written by people | cross-entropy on **answer** tokens only | the format: answer the request | `red:` → `cherry`: 0% → 92% |
| reward model | pairs: chosen ≻ rejected | $-\log\sigma(r_c - r_r)$ | a score that matches people's taste | agrees with Captain Arr on 100% of new pairs |
| RLHF | prompts; the policy writes its own answers | $-A \log\pi(y) + \beta\,\text{KL}$ | prefer answers people like | r's per word 0.36 → 0.64, still 99% real fruit |
| DPO | the same pairs | $-\log\sigma(\beta[\Delta \log\frac{\pi}{\pi_{\text{ref}}}])$ | the same, without RL | 0.36 → 0.68, 88% real fruit, half the time |
| RLVR / GRPO | prompts + a checker | group advantages $\times \log\pi(y)$ | get checkable things right | spelling 0.38 → 0.83 |

## The ideas that keep coming back

1. **Everything is "make some outputs more likely".** SFT does it with given answers, RL with the model's own answers weighted by
   an advantage, DPO with pairs. Under the hood it's always $\log \pi(\text{token})$, the same quantity as in cross-entropy ([lesson 09](09_cross_entropy.md)).
2. **A baseline turns "good" into "better than usual".** Running average (30), batch mean (31), critic (34), group (36).
3. **Stay close to where you started.** A reward model is only right near the answers it was trained on. The KL leash (34), the
   reference model inside DPO (35), PPO's clipping (34) — all keep the policy from wandering into nonsense that scores well.
4. **Exploration.** RL only learns about answers it actually tries (29). DPO never tries anything new (35); RLVR depends on the model
   *sometimes* getting it right (36).

## Try it

Run the whole pipeline on the fruit model in one go — every number in lessons 29–36 comes from here (about 3 minutes on a laptop CPU):

```
python -m models.rl.experiments
python lessons/figures/make_figures.py      # redraw the figures from the new results
```

## Check yourself

1. Which stages need people, and what do they have to do?
2. You want a model that's better at maths. Which stage-3 method would you choose, and why?

<details><summary>Answers</summary>

1. SFT: people *write* good answers (expensive). Reward model / DPO: people *compare* answers (much cheaper). RLVR: no people
   per example — someone writes the checker once.
2. RLVR (e.g. GRPO): maths answers can be checked, so the reward is exact and can't be gamed the way a reward model can, and the model
   can practise on as many problems as you have answers for.
</details>

<details><summary>Going deeper: AI feedback, and references</summary>

**AI feedback (RLAIF, Constitutional AI).** Instead of people comparing answers, a strong model compares them, guided by a written
list of principles ("the constitution"). Cheaper and faster, and the principles are explicit — but the model's blind spots become
the reward's blind spots.

**References** (the papers behind lessons 28–37):

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [free online](http://incompleteideas.net/book/the-book-2nd.html)
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8. (REINFORCE)
- Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. *Biometrika*, 39.
- Christiano, P. et al. (2017). *Deep reinforcement learning from human preferences*. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
- Schulman, J. et al. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Ouyang, L. et al. (2022). *Training language models to follow instructions with human feedback* (InstructGPT). [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- Bai, Y. et al. (2022). *Constitutional AI: Harmlessness from AI Feedback*. [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
- Rafailov, R. et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Shao, Z. et al. (2024). *DeepSeekMath* (GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
</details>

---
[Course map](../README.md) · Prev: [36](36_grpo_and_verifiable_rewards.md)

That's the end of the course — from a single slope in [lesson 02](02_gradients.md) to a model that learns what a pirate likes. 🏴‍☠️
