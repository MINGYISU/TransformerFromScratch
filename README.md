# TransformerFromScratch

**Learn how a transformer and a large language model (LLM) work, one small idea at a time.**

This is a tutorial, not a tool. Each lesson explains **one concept** of LLMs —
what a tensor is, what a gradient is, why we minimise a loss, how attention works — first in plain
words, pictures and a tiny example you could do by hand, and only then in code.

PyTorch is our **calculator**: we use its tensors and its automatic gradients, and nothing else.
Every part of the GPT itself — layers, attention, the model, the loss, the optimizer — is written by hand.
(PyTorch's ready-made versions appear only in the tests, as the answer key.)

The finished model learns to spell fruit names: give it `ba` and it writes `banana`.
Then, with reinforcement learning, it learns to answer requests and to please a picky pirate judge — the same
steps (SFT, reward models, RLHF, DPO, GRPO) that turn an LLM into a chat assistant.

## The rules

1. **Concept first, code second.** Every lesson starts with the idea and the math, small enough to do by hand.
   Code comes after, to check the idea and let you play with it.
2. **One idea per lesson.** Each lesson fits on a screen or two.
3. **Simplest version first.** Extra details are folded away in a *Going deeper* box — skip them on a first read.
4. **Everything runs.** Each lesson's code runs top to bottom, and `pytest` checks every lesson.

## How to read a lesson

| Section | What it gives you |
|---|---|
| **In one sentence** | the idea, as short as possible |
| **The idea** | why it exists, in words and pictures, with a tiny example |
| **Code** | the real code from this repo |
| **Try it** | something to run and look at |
| **Check yourself** | a question or two (answers folded) |
| **Going deeper** | optional extras |

## Three tracks

The course is split into three folders. Pick the one that matches what you know today.

| Track | For you if… | Style |
|---|---|---|
| 🟢 [**1 · Basic**](lessons/1_basic/00_what_is_a_transformer.md) | you have never heard of LLMs | plain words, pictures, hand-sized examples; the whole story from "what is a number grid" to a GPT that writes words. Complete on its own. |
| 🟡 [**2 · Intermediate**](lessons/2_intermediate/01_metrics.md) | you know some deep learning (layers, backprop, a training loop) | the machinery to build, train and evaluate an LLM that works well; how real models are built and adapted; the basics of RL and post-training |
| 🔴 [**3 · Advanced**](lessons/3_advanced/01_text_generation_as_rl.md) | you want to go deeper into AI research | the mathematics and the newest ideas. Every lesson starts with a short recap of what it builds on, then goes straight to the hard part. |

- Each lesson lives in **exactly one** track. A lesson is named by its track letter and number: **B**13 is Basic lesson 13, **I**05 is Intermediate lesson 5, **A**03 is Advanced lesson 3.
- Basic lessons end with a **Go further** link to the harder lesson on the same topic. Advanced lessons begin with a **recap** of the easier lessons they build on.
- Do the tracks in order, or jump straight to the one you need.

## Course map

### 🟢 Basic: from numbers to a GPT
| # | Lesson | Idea |
|---|---|---|
| B00 | [What is a transformer?](lessons/1_basic/00_what_is_a_transformer.md) | an LLM guesses the next token; what is inside; how it learns |
| B01 | [Tensors](lessons/1_basic/01_tensors.md) | scalars, vectors, matrices; the dot product |
| B02 | [Gradients](lessons/1_basic/02_gradients.md) | the slope of $x^2$, and which way is downhill |
| B03 | [Loss](lessons/1_basic/03_loss.md) | one number for "how wrong" |
| B04 | [Gradient descent](lessons/1_basic/04_gradient_descent.md) | walk downhill, step by step |
| B05 | [Linear layer](lessons/1_basic/05_linear_layer.md) | a neuron = weighted sum + bias |
| B06 | [Activation functions](lessons/1_basic/06_activations.md) | ReLU, GELU: bending straight lines |
| B07 | [Your first neural network](lessons/1_basic/07_first_neural_network.md) | a tiny network learns XOR |
| B08 | [Softmax](lessons/1_basic/08_softmax.md) | scores → probabilities |
| B09 | [Cross-entropy loss](lessons/1_basic/09_cross_entropy.md) | $-\log p(\text{correct answer})$ |
| B10 | [Tokenizer](lessons/1_basic/10_tokenizer.md) | characters → ids, padding, `<EOS>` |
| B11 | [Token embeddings](lessons/1_basic/11_token_embeddings.md) | a learnable vector per token |
| B12 | [Positional embeddings](lessons/1_basic/12_positional_embeddings.md) | telling the model *where* each token is |
| B13 | [Attention](lessons/1_basic/13_attention.md) | $\text{softmax}(QK^\top / \sqrt{d}) V$ |
| B14 | [Masks](lessons/1_basic/14_masks.md) | no peeking at the future |
| B15 | [The transformer block](lessons/1_basic/15_the_transformer_block.md) | attention + feed-forward + residual + LayerNorm, in plain words |
| B16 | [Assembling GPT](lessons/1_basic/16_assemble_gpt.md) | embeddings → blocks → logits |
| B17 | [Next-token training](lessons/1_basic/17_next_token_training.md) | target = input shifted by one |
| B18 | [Generating text](lessons/1_basic/18_generation.md) | sample, append, repeat |

### 🟡 Intermediate: build it, train it, adapt it
| # | Lesson | Idea |
|---|---|---|
| I01 | [Metrics](lessons/2_intermediate/01_metrics.md) | accuracy, perplexity, precision/recall/F1, hit@k, MRR, nDCG |
| I02 | [Momentum and Adam](lessons/2_intermediate/02_momentum_and_adam.md) | smarter steps than plain SGD; AdamW |
| I03 | [Training tricks](lessons/2_intermediate/03_training_tricks.md) | lr warmup/decay, gradient clipping, dropout |
| I04 | [Multi-head attention](lessons/2_intermediate/04_multi_head_attention.md) | several attentions side by side |
| I05 | [Layer normalization](lessons/2_intermediate/05_layer_norm.md) | keeping numbers in a healthy range |
| I06 | [Residual connections and the feed-forward network](lessons/2_intermediate/06_residual_and_feed_forward.md) | $x + f(x)$ |
| I07 | [The transformer block](lessons/2_intermediate/07_transformer_block.md) | putting the pieces together, line by line |
| I08 | [Training it end to end](lessons/2_intermediate/08_train_end_to_end.md) | the full loop, reading the log, evaluating, saving and loading |
| I09 | [Training experiments](lessons/2_intermediate/09_training_experiments.md) | batch size, model size, learning rate, tricks: what works best, measured |
| I10 | [MyGPT, the complete picture](lessons/2_intermediate/10_mygpt_complete_picture.md) | the famous transformer figure, box by box, mapped to our code |
| I11 | [What is reinforcement learning?](lessons/2_intermediate/11_what_is_rl.md) | no right answer, only a reward: agent, action, policy |
| I12 | [Bandits: learning from rewards](lessons/2_intermediate/12_bandits.md) | explore vs exploit; UCB, Thompson sampling |
| I13 | [Policy gradient (REINFORCE)](lessons/2_intermediate/13_policy_gradient.md) | $-A \log \pi(a)$: cross-entropy on your own choice, weighted by the advantage |
| I14 | [Instruction tuning (SFT)](lessons/2_intermediate/14_instruction_tuning.md) | train on request → answer, grade only the answer |
| I15 | [Post-training, the complete picture](lessons/2_intermediate/15_post_training_complete_picture.md) | pretraining → SFT → RLHF / DPO / RLVR, mapped to our code |

### 🔴 Advanced: the maths of post-training
| # | Lesson | Idea |
|---|---|---|
| A01 | [Text generation as RL](lessons/3_advanced/01_text_generation_as_rl.md) | a word is an episode; $\log \pi(\text{word})$ = sum over its tokens |
| A02 | [Reward models: learning from preferences](lessons/3_advanced/02_reward_models.md) | learn scores from "which is better?" (Bradley–Terry); best-of-n |
| A03 | [RLHF: reinforcement learning from human feedback](lessons/3_advanced/03_rlhf.md) | RL on a reward model, with a KL leash against reward hacking; PPO |
| A04 | [DPO: preferences without RL](lessons/3_advanced/04_dpo.md) | the same goal as RLHF, as a simple loss on preference pairs |
| A05 | [GRPO and verifiable rewards](lessons/3_advanced/05_grpo_and_verifiable_rewards.md) | a checker as the reward, the group as the baseline; reasoning models |

### 🚧 Planned
New lessons come in this order, one track at a time.

| Track | Topic | Idea |
|---|---|---|
| 🟢 | Sampling | temperature: how bold should the next pick be? |
| 🟡 | Sampling strategies | greedy, top-k, top-p |
| 🟡 | Subword tokenizers (BPE) | merge frequent letter pairs into tokens, like GPT-2 |
| 🟡 | KV cache | don't recompute the past: much faster generation |
| 🟡 | RMSNorm, RoPE, SwiGLU | the modern replacements for LayerNorm, position tables and the feed-forward layer |
| 🟡 | What to supervise | loss masks, packing |
| 🟡 | LoRA | adapt a trained model by training a few small matrices |
| 🟡 | Text embeddings and InfoNCE | pooling a model into one vector; contrastive learning |
| 🔴 | Grouped-query attention, MLA, mixture of experts | save memory and compute at scale |
| 🔴 | Memory, precision and distributed training | bf16, optimizer state, DDP / FSDP / ZeRO |
| 🔴 | GradCache | huge contrastive batches in small memory |
| 🔴 | Images as tokens and CLIP-style embeddings | patches, a shared text–image space (toy images, no downloads) |
| 🔴 | DPO variants and reasoning models | likelihood displacement, IPO / SimPO; R1-Zero vs distillation; pass@k |

## Project structure

```
lessons/
  1_basic/            🟢 for people who have never heard of LLMs
  2_intermediate/     🟡 for people with some deep-learning background
  3_advanced/         🔴 for people who want to go deeper into AI research
  figures/            plots used in the lessons (+ make_figures.py to redraw them)
modules/
  function.py         the math as plain functions: relu, gelu, softmax, log_softmax, log_sigmoid, dropout, linear, layer_norm, attention, mha
  module.py           classes that hold weights: Module, Parameter, Linear, LayerNorm, attention, block
  loss.py             mse, cross_entropy (with ignore_index and label smoothing)
  optim.py            SGD (+ momentum), Adam, AdamW, warmup_cosine_lr, clip_grad_norm
  metrics.py          accuracy, perplexity, precision, recall, f1, hit_at_k, mrr, ndcg_at_k
  rl.py               reinforcement learning: discounted_returns, reinforce_loss, group_advantages, ppo_clip_loss,
                      kl_divergence, bradley_terry_loss, dpo_loss
models/mlp/
  xor.py              the smallest interesting network: learns XOR
models/example/
  tokenizer.py        character-level tokenizer
  model.py            MyGPT: the full model + text generation
  train.py            next-token training on fruit names (AdamW, lr schedule, clipping, metrics)
models/rl/
  bandit.py           slot machines: ε-greedy, UCB, Thompson sampling, REINFORCE
  sft.py              instruction tuning: 'red:' -> 'cherry'
  preferences.py      Captain Arr, the pirate who prefers words with more r's
  reward_model.py     MyGPT with a one-number head, trained on his choices; best-of-n
  rl_text.py          policy gradient on MyGPT: REINFORCE, RLHF (KL leash), GRPO
  dpo.py              DPO on the same preference pairs
  experiments.py      runs everything behind lessons I12-I15 and A01-A05 -> rl_results.json
demo.py               generate fruit names with the trained model
tests/                our code vs PyTorch's, plus a runner for every lesson
```

## Acknowledgements

Inspired by OpenAI's GPT-2 and many from-scratch tutorials.

- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI. [GitHub](https://github.com/openai/gpt-2)
- Vaswani, A. et al. (2017). *Attention Is All You Need*. [arXiv](https://arxiv.org/abs/1706.03762)
- PyTorch. [GitHub](https://github.com/pytorch/pytorch)
- tiny-gpt2. [GitHub](https://github.com/sdiehl/tiny-gpt2)

## License

MIT — see [LICENSE](LICENSE).
