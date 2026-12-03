# I11 · Sampling strategies: greedy, top-k, top-p

**Track: 🟡 Intermediate**

> In one sentence: the model gives a probability for every token; a *sampling strategy* decides which tokens are even allowed
> to be picked, so we get variety without nonsense: **greedy** (only the best), **top-k** (the $k$ best), **top-p** (the best tokens
> that together hold probability $p$).

## The idea

You know temperature ([B19](../1_basic/19_temperature.md)): it reshapes the probabilities but keeps every token possible.
That is risky because a vocabulary has tens of thousands of tokens, and the **tail** (all the very unlikely ones) adds up.
If 2,000 tokens each have probability 0.0001, together they get picked 20% of the time, and every one of them is a mistake.
So most strategies **cut the tail** and renormalise what is left.

| strategy | allowed tokens | trade-off |
|---|---|---|
| **greedy** | only the single best | deterministic and safe, but repetitive; can get stuck in loops |
| **pure sampling** ($t=1$) | all of them | faithful to the model, but the tail causes slips |
| **top-k** | the $k$ most likely | simple; but is $k=40$ right when the model is sure (1 sensible token) *and* when it is unsure (500)? |
| **top-p** (nucleus) | the smallest set of best tokens with total probability $\ge p$ | adapts: few tokens when confident, many when uncertain |

Top-p fixes top-k's weakness: the number of allowed tokens follows the model's own confidence.

In practice, strategies are combined. The standard order is: **temperature → top-k → top-p → softmax → sample**.

## By hand

Probabilities for five tokens: $[0.50,\ 0.30,\ 0.10,\ 0.06,\ 0.04]$.

- **Top-k, $k=2$:** keep $0.50, 0.30$; renormalise by their sum $0.8$: $[0.625,\ 0.375]$.
- **Top-p, $p=0.9$:** running totals are $0.50,\ 0.80,\ 0.90,\ 0.96,\ 1.00$. A token stays if the total *before* it is still below $0.9$:
  the first three stay (totals before: $0,\ 0.5,\ 0.8$), the fourth is dropped (total before: $0.9$). Renormalise by $0.9$: $[0.56,\ 0.33,\ 0.11]$.

Now a confident model: $[0.95,\ 0.02,\ 0.01,\ 0.01,\ 0.01]$. Top-k with $k=2$ still lets in a 2% token; top-p with $p=0.9$ keeps only the first token.

## Code

[`modules/sampling.py`](../../modules/sampling.py). Both filters set removed tokens to $-\infty$, which softmax turns into probability 0:

```python
import torch
from modules.function import softmax

def top_k_filter(logits, k):
    kth_best = logits.topk(k, dim=-1).values[..., -1:]               # the k-th largest score
    return logits.masked_fill(logits < kth_best, -float('inf'))

def top_p_filter(logits, p):
    probs = softmax(logits)
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    drop_sorted = sorted_probs.cumsum(dim=-1) - sorted_probs >= p    # total BEFORE this token already reached p
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)   # back to the original token order
    return logits.masked_fill(drop, -float('inf'))
```

`next_token_probs(logits, temperature, top_k, top_p)` chains them, and `MyGPT.generate` accepts the same three arguments.
(In the tests, our filters are checked against the ones in Hugging Face `transformers`.)

## Try it

The five-token example from above:

```python
from modules.sampling import top_k_filter, top_p_filter, next_token_probs

probs = torch.tensor([[0.50, 0.30, 0.10, 0.06, 0.04]])
logits = probs.log()                                  # any logits that give these probabilities
print(softmax(top_k_filter(logits, 2)))               # [0.625, 0.375, 0, 0, 0]
print(softmax(top_p_filter(logits, 0.9)))             # [0.556, 0.333, 0.111, 0, 0]

confident = torch.tensor([[0.95, 0.02, 0.01, 0.01, 0.01]]).log()
print(softmax(top_p_filter(confident, 0.9)))          # only one token is left
```

Now the fruit model. Prompts are single letters, so there are several right answers. One run (220 samples each):

```python
from models.example.train import train, FRUITS

torch.manual_seed(0)
model = train(steps=600, save_dir=None, verbose=False)
tok, eos = model.tokenizer, model.tokenizer.vocabulary['<EOS>']
first_letters = sorted({fruit[0] for fruit in FRUITS})

def try_setting(name, **settings):
    torch.manual_seed(1)
    prompts, _ = tok.tokenize(first_letters * 20, add_eos=False)
    words = tok.decode(model.generate(prompts, max_new_tokens=12, eos_token_id=eos, **settings).tolist())
    real = [w for w in words if w in FRUITS]
    print(f'{name:18} {len(real) / len(words):4.0%} real, {len(set(real)):2d} different fruits, {len(set(words)):3d} different words')

try_setting('greedy', greedy=True)
try_setting('t=1')
try_setting('t=1.5', temperature=1.5)
try_setting('t=1.5, top-k 3', temperature=1.5, top_k=3)
try_setting('t=1.5, top-p 0.9', temperature=1.5, top_p=0.9)
```

| setting | real fruit | different fruits | different words |
|---|---|---|---|
| greedy | 100% | 11 | 11 |
| $t=1$ | 98% | 20 | 25 |
| $t=1.5$ | 60% | 20 | 107 |
| $t=1.5$, top-k 3 | 90% | 20 | 40 |
| $t=1.5$, top-p 0.9 | 89% | 20 | 43 |

Greedy gives one answer per letter (11 fruits for 11 letters). At $t=1.5$ the model is varied but 40% of the words are not fruits.
Cutting the tail brings most of the quality back **while keeping every fruit reachable**.

## Check yourself

1. Why does top-p always keep at least one token, even for very small $p$?

<details><summary>Answer</summary>

A token is dropped only if the total *before* it already reached $p$. For the best token that total is 0, so it always stays.
</details>

2. Our filters set tokens to $-\infty$ instead of removing them. Why?

<details><summary>Answer</summary>

It keeps the tensor shape `[..., V]` fixed, and $e^{-\infty} = 0$, so softmax gives those tokens exactly zero probability and renormalises the rest.
</details>

<details><summary>Going deeper: other tricks</summary>

- **min-p** keeps tokens with probability at least (a fraction) $\times$ the best token's probability. Like top-p, it adapts to confidence, and it is cheaper to compute.
- **Repetition penalties** lower the scores of tokens already written, against loops.
- **Beam search** keeps the best few *whole sequences* instead of one random path. It is common for translation, rare for chat.
- Greedy and low temperature are great for answers with one right result (code, maths). Higher temperature and top-p suit creative writing.
</details>

## Go further

🔴 Sampling many answers and keeping the one a checker likes is the heart of [reasoning models (A15)](../3_advanced/15_reasoning_models.md).

---
[Course map](../../README.md) · Prev: [I10 · MyGPT, the complete picture](10_mygpt_complete_picture.md) · Next: [I12 · Subword tokenizers (BPE)](12_bpe_tokenizer.md)
