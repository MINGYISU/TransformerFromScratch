# B18 · Generating text

**Track: 🟢 Basic**

> In one sentence: to write text, ask the model for the next token, add it to the input, and repeat.

## The idea

The model gives a prediction at every position, but for writing we only need the **last** one
(it has seen the whole text so far):

```
'ap'      -> model -> probabilities for next token -> pick 'p'
'app'     -> model -> ... -> pick 'l'
'appl'    -> model -> ... -> pick 'e'
'apple'   -> model -> ... -> pick <EOS>  -> stop
```

This is called **autoregressive** generation. How do we "pick"? We **sample** from the
probabilities: a token with probability 0.7 is picked 70% of the time. This makes the output varied.

## Code

`MyGPT.generate` in [`models/example/model.py`](../../models/example/model.py), simplified to one text:

```python
import torch
from modules.function import softmax

def generate(model, ids, max_new_tokens=20, eos_token_id=None):
    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :]                     # [1, T, V] -> last position [1, V]
        probs = softmax(logits)                           # scores -> probabilities
        next_id = torch.multinomial(probs, num_samples=1) # sample one token   [1, 1]
        ids = torch.cat([ids, next_id], dim=-1)           # append and repeat
        if next_id.item() == eos_token_id:
            break
    return ids
```

## Try it

Train a small model for a few seconds (not saved), then let it spell fruit names:

```python
from models.example.train import train

torch.manual_seed(0)
model = train(steps=600, save_dir=None)
tok = model.tokenizer
eos = tok.vocabulary['<EOS>']

for prompt in ['ba', 'ch', 'gr']:
    ids, _ = tok.tokenize([prompt], add_eos=False)    # no <EOS> on a prompt!
    print(prompt, '->', tok.decode(generate(model, ids, eos_token_id=eos).tolist())[0])
```

## Check yourself

1. Our model re-reads the whole text for every new token. Why is that wasteful?

<details><summary>Answer</summary>

The keys and values of earlier tokens never change (the causal mask means they don't see new tokens),
yet we recompute them each step. Real systems cache them — the "KV cache" ([I13](../2_intermediate/13_kv_cache.md)).
</details>

<details><summary>Going deeper: always the best token?</summary>

Instead of sampling you could always pick the most likely token ("greedy"). That is deterministic, but it can get repetitive.
Choosing *how* to pick is the topic of the next lesson, [B19 · Temperature](19_temperature.md).
</details>

## Go further

🟡 You now know how a GPT works. How does a plain next-token predictor become a chat assistant? [Post-training, the complete picture (I26)](../2_intermediate/26_post_training_complete_picture.md). 🔴 The mathematics behind it is in the [advanced track](../3_advanced/09_text_generation_as_rl.md).

---
[Course map](../../README.md) · Prev: [B17 · Next-token training](17_next_token_training.md) · Next: [B19 · Temperature: how bold should the pick be?](19_temperature.md)
