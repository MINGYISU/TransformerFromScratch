# B19 · Temperature: how bold should the pick be?

**Track: 🟢 Basic**

> In one sentence: before we pick the next token, we can divide the model's scores by a number called the
> **temperature**: below 1 the model plays it safe, above 1 it takes risks.

## The idea

When our model writes (lesson [B18](18_generation.md)), it gives every token a probability, and we pick one at random using those
probabilities. Sometimes we want a safer pick, sometimes a more surprising one. One small knob does both.

Remember [softmax](08_softmax.md): it turns **scores** (called *logits*) into probabilities. The **temperature** $t$ changes the
scores *before* softmax by dividing them:

```math
p_i = \frac{e^{z_i / t}}{\sum_j e^{z_j / t}}
```

- **$t < 1$ (cold):** the gaps between scores grow, so the favourite takes almost everything. Safe, repetitive.
- **$t = 1$:** no change. We sample from exactly what the model learned.
- **$t > 1$ (hot):** the gaps shrink, so unlikely tokens get a real chance. Creative, but it can also make mistakes.
- **$t \to 0$:** always pick the favourite (called *greedy*). **$t \to \infty$:** every token equally likely.

## By hand

Three tokens with scores $z = [2, 1, 0]$:

| temperature | scores after dividing | probabilities |
|---|---|---|
| $t = 0.5$ | $[4, 2, 0]$ | 0.87, 0.12, 0.02 |
| $t = 1$ | $[2, 1, 0]$ | 0.67, 0.24, 0.09 |
| $t = 2$ | $[1, 0.5, 0]$ | 0.51, 0.31, 0.19 |

The order never changes: the best token stays the best. Only how much we favour it changes.

## Code

Just one line more than before. From [`modules/sampling.py`](../../modules/sampling.py):

```python
import torch
from modules.function import softmax
from modules.sampling import apply_temperature

def next_token_probs(logits, temperature=1.0):
    return softmax(apply_temperature(logits, temperature))   # logits / temperature, then softmax
```

`MyGPT.generate` takes a `temperature` argument that does exactly this before it samples.

## Try it

First the three tokens from the table:

```python
logits = torch.tensor([2.0, 1.0, 0.0])
for t in (0.5, 1.0, 2.0):
    print(t, next_token_probs(logits, t))
```

Now the real model. We give it only one letter, so it has many fruits to choose from, and count how many different words come out:

```python
from models.example.train import train, FRUITS

torch.manual_seed(0)
model = train(steps=600, save_dir=None, verbose=False)
tok = model.tokenizer
eos = tok.vocabulary['<EOS>']
first_letters = sorted({fruit[0] for fruit in FRUITS})            # a, b, c, d, ...

for t in (0.3, 1.0, 2.0):
    prompts, _ = tok.tokenize(first_letters * 20, add_eos=False)
    words = tok.decode(model.generate(prompts, max_new_tokens=12, eos_token_id=eos, temperature=t).tolist())
    real = sum(word in FRUITS for word in words) / len(words)
    print(f't={t}: {real:.0%} real fruit, {len(set(words))} different words, e.g. {words[:5]}')
```

The result (one run; yours may differ a little):

| temperature | real fruit names | different words |
|---|---|---|
| 0.3 | 100% | 19 |
| 1.0 | 95% | 32 |
| 2.0 | 15% | 196, mostly nonsense |

At $t = 0.3$ the model always gives the same safe answer for a letter. At $t = 2$ it makes up things like `apPr$WJooClmu`.

## Check yourself

1. Which temperature would you use for a model answering a maths question? For one writing a poem?

<details><summary>Answer</summary>

Maths: a low temperature (or greedy), because there is one right answer and risks only cause mistakes.
Poem: a higher one, because variety and surprise are the point.
</details>

2. Does changing the temperature change what the model *knows*?

<details><summary>Answer</summary>

No. The model's scores are the same. Temperature only changes how we *choose* from them.
</details>

<details><summary>Going deeper: why "temperature"?</summary>

Softmax is the same formula physicists use for how many particles sit in each energy level at a given temperature
(the Boltzmann distribution). Hot: particles spread over many levels. Cold: they all settle in the lowest one.
</details>

## Go further

🟡 Temperature has two cousins that cut off the unlikely tokens entirely: [sampling strategies: greedy, top-k, top-p (I11)](../2_intermediate/11_sampling_strategies.md).

---
[Course map](../../README.md) · Prev: [B18 · Generating text](18_generation.md)
