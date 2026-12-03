# I14 · Instruction tuning (SFT)

**Track: 🟡 Intermediate**

> In one sentence: to turn a text-continuer into an assistant, keep training it with next-token prediction on
> examples of **requests followed by good answers** — and grade only the answers.

## The idea

A pretrained model ([lesson I08](08_train_end_to_end.md)) does one thing: continue text the way its training data would.
Ask a model trained on the internet "What's the capital of France?" and it may well continue with
"What's the capital of Germany?" — that's what lists of quiz questions look like.

**Supervised fine-tuning (SFT)**, or **instruction tuning**, is the first step of turning it into an assistant:
collect examples of *instruction → good answer* (written by people), and keep training on them.
Nothing new is needed — it's the same next-token training ([lesson B17](../1_basic/17_next_token_training.md)) with one change:

**we only grade the answer.** The instruction is given by the user; the model should learn to *answer* it, not to
*write* instructions. So the instruction's positions get the target "ignore" — exactly the `ignore_index` we already use for padding ([lesson B09](../1_basic/09_cross_entropy.md)).

Our toy version: our fruit model only knows how to spell fruit names. We teach it to follow a request for a color:

| instruction | good answers |
|---|---|
| `red:` | apple, cherry, berry, lychee |
| `yellow:` | banana, lemon |
| `green:` | lime, kiwi, pear, guava, melon |
| `orange:` | orange, peach, papaya, mango |
| `purple:` | grape, plum, fig |
| `brown:` | coconut, date |

## By hand

The example `red:cherry` becomes input and target, shifted by one, as always — but the targets that belong to the instruction are ignored (`-`):

```
input:   r  e  d  :  c  h  e  r  r  y
target:  -  -  -  c  h  e  r  r  y  <EOS>
```

The first graded prediction is "after `red:` comes `c`": choosing a red fruit is part of the answer.

## Code

`get_sft_batch` in [`models/rl/sft.py`](../../models/rl/sft.py), simplified (target 0 = ignored):

```python
import random
import torch
from models.rl.sft import COLORS, follows_instructions
from models.rl.common import load_model, sample
from modules.loss import cross_entropy
from modules.optim import AdamW

def get_sft_batch(tokenizer, batch_size=16):
    colors = random.choices(list(COLORS), k=batch_size)
    texts = [f'{c}:' + random.choice(COLORS[c]) for c in colors]
    ids, _ = tokenizer.tokenize(texts)
    input_ids, target_ids = ids[:, :-1], ids[:, 1:].clone()
    for row, color in enumerate(colors):
        target_ids[row, :len(color)] = 0                  # don't grade the instruction 'color:'
    return input_ids, target_ids
```

The training loop is the one from [lesson I08](08_train_end_to_end.md), with `ignore_index=0`.

## Try it

Before SFT, the model has never seen a `:` and doesn't know what to do after `red:`:

```python
torch.manual_seed(0)
random.seed(0)
model = load_model()                                      # the trained fruit model from lesson I08
print(sample(model, ['red:'] * 4)[1])                     # nothing useful: it has only ever seen plain fruit names

opt = AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
for step in range(300):
    input_ids, target_ids = get_sft_batch(model.tokenizer)
    logits = model(input_ids)
    loss = cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1), ignore_index=0)
    opt.zero_grad()
    loss.backward()
    opt.step()

print(sample(model, ['red:'] * 4)[1], sample(model, ['purple:'] * 4)[1])
print('follows instructions:', follows_instructions(model))   # fraction of answers with the right color
```

With 500 steps (`python -m models.rl.experiments`):

| | follows the instruction | spells plain fruit names (prompt = a first letter) |
|---|---|---|
| before SFT | 0% | 100% |
| after SFT | **92%** | 64% |

It learned the new skill — and partly **forgot** the old one: given just `b`, it now often writes nonsense,
because for 500 steps every training text started with a color.

## Check yourself

1. Why not grade the instruction tokens too?
2. How would you stop the model from forgetting how to spell plain fruit names?

<details><summary>Answers</summary>

1. Then the model would also learn to *write* instructions — e.g. to predict `d` after `re`. Wasted effort at best;
   at worst, a chatbot that continues the user's question instead of answering it.
2. Mix some of the original training data (plain fruit names) into every SFT batch. Real SFT recipes do this, or keep
   the fine-tuning short with a small learning rate.
</details>

<details><summary>Going deeper: chat templates, and why SFT is not the end</summary>

**Chat templates.** Real assistants use special tokens to mark who is speaking, e.g.
`<|user|> What's 2+2? <|assistant|> 4 <|end|>`. Our `color:` is a tiny version of the same idea. Only the assistant's
tokens are graded.

**The limit of SFT.** SFT can only copy the demonstrations. It needs people to *write* great answers — slow and expensive —
and it can't learn "this answer is better than that one", only "this is *an* answer". The next lessons learn from
**comparisons** instead: much easier for people to give, and they tell the model which direction is better
([33 · Reward models](../3_advanced/02_reward_models.md)).

**LoRA.** Fine-tuning all weights of a big model is costly. LoRA freezes them and trains small extra matrices instead —
a topic for the advanced track.
</details>

---
[Course map](../../README.md) · Prev: [I13 · Policy gradient (REINFORCE)](13_policy_gradient.md) · Next: [I15 · Post-training, the complete picture](15_post_training_complete_picture.md)
