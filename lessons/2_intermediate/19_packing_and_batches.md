# I19 · Packing and batch arithmetic

**Track: 🟡 Intermediate**

> In one sentence: real training does not waste positions on padding (it **packs** many short texts into fixed-size blocks), and when a batch is too big for memory,
> it is split into **micro-batches** whose gradients are added up, which gives the same result *only if* we divide by the total number of tokens.

## The idea

**Packing.** So far we padded every batch to its longest word ([B10](../1_basic/10_tokenizer.md)), and the loss ignores the padding. But the model still *computes* on those positions, so the
work is wasted. For our fruit words, a batch of 8 is on average 18% padding, and a batch of 32 is 23% (the longest word in the batch decides the length).

Packing removes it: glue all the texts into one long stream, with `<EOS>` between them, and cut the stream into blocks of equal length:

```
apple<EOS>banana<EOS>orange<EOS>grape<EOS>lemon<EOS>   →   [apple<EOS>banana<EOS>or] [ange<EOS>grape<EOS>le] [mon<EOS> ...
```

Every position is a real token, so **no work is wasted** and every block has the same shape. Two things to know: a word can be cut in the middle (fine, the next block's target is the shifted text), and tokens may
attend to the *previous* text in the same block. The `<EOS>` tells the model that a new text begins, which is usually enough (real systems can also mask attention across texts).

**Batch arithmetic.** Three numbers set how much text one optimizer step sees:

```math
\text{tokens per step} = \text{micro-batch size} \times \text{sequence length} \times \text{accumulation steps} \times \text{number of GPUs}
```

If the batch you want does not fit in memory, run several smaller **micro-batches**, calling `backward()` on each one **without** `zero_grad()` in between. Gradients add up
(PyTorch adds new gradients on top of old ones, as we noted in [B04](../1_basic/04_gradient_descent.md)), and one `step()` follows at the end.

**The trap.** The loss is an *average over tokens*. If micro-batches contain different numbers of real tokens (padding!), averaging each micro-batch's own average is **not** the same as the average of the big batch.
Correct recipe: add up the *sum* of the token losses in every micro-batch and divide by the **total number of tokens** of the whole step.

## By hand

Two micro-batches. The first has 1 real token with loss 4. The second has 3 real tokens with loss 1, 1, 1.

- The big batch (4 tokens): $\frac{4 + 1 + 1 + 1}{4} = 1.75$.
- Mean of the micro-batch means: $\frac{1}{2}\left(\frac{4}{1} + \frac{3}{3}\right) = 2.5$. **Wrong:** it lets the one lonely token count as much as three.
- Sum divided by total tokens: $\frac{4 + 3}{4} = 1.75$. **Right.**

## Code

[`models/example/packing.py`](../../models/example/packing.py):

```python
import torch
from modules.loss import cross_entropy

def pack(tokenizer, words, block_size):
    vocab, eos = tokenizer.vocabulary, tokenizer.vocabulary['<EOS>']
    stream = []
    for word in words:
        stream += [vocab.get(c, 0) for c in word] + [eos]                     # one long stream
    n = (len(stream) - 1) // block_size
    ids = torch.tensor(stream[:n * block_size + 1])
    return ids[:-1].view(n, block_size), ids[1:].view(n, block_size)          # inputs, and targets shifted by one

def loss_sum(model, input_ids, target_ids):
    logits = model(input_ids)
    flat = target_ids.reshape(-1)
    n_tokens = (flat != 0).sum()                                              # padding does not count
    mean = cross_entropy(logits.reshape(-1, logits.size(-1)), flat, ignore_index=0)
    return mean * n_tokens, n_tokens                                          # the SUM of the token losses, and how many
```

## Try it

```python
import random
from models.example.model import MyGPT
from models.example.train import FRUITS
from models.example.packing import pack, padding_fraction, loss_sum, gradient_of

model = MyGPT(max_seq_length=100, embed_dim=16, num_layers=1, num_heads=2)
tok = model.tokenizer

inputs, targets = pack(tok, FRUITS * 3, block_size=16)
print(inputs.shape, 'blocks, padding tokens:', (inputs == 0).sum().item())      # 0
print(tok.decode(inputs[:2].tolist()))                                          # words glued together, cut at 16 tokens (decode hides the <EOS> tokens)

for batch_size in (1, 8, 32):
    print(f'batch of {batch_size:2d}: {padding_fraction(FRUITS, batch_size):.0%} of the positions are padding')
```

Now accumulation. Same 8 words, processed as one batch or as two **unequal** micro-batches (2 words + 6 words):

```python
random.seed(0)
torch.manual_seed(0)
ids, _ = tok.tokenize(random.choices(FRUITS, k=8))
X, Y = ids[:, :-1], ids[:, 1:]

one_batch = gradient_of(model, [(X, Y)])
micro = [(X[:2], Y[:2]), (X[2:], Y[2:])]
print('real tokens in each micro-batch:', [(y != 0).sum().item() for _, y in micro])

right = gradient_of(model, micro, normalise='tokens')       # sum of token losses / total tokens
wrong = gradient_of(model, micro, normalise='micro')        # mean of the micro-batch means
print('divide by all tokens   :', (right - one_batch).abs().max().item())      # about 1e-7: the same gradient
print('mean of micro-batches  :', (wrong - one_batch).abs().max().item())      # about 0.08: a different gradient!
print('(for scale, the largest gradient entry is', one_batch.abs().max().item(), ')')
```

The correct recipe gives the big batch's gradient to 7 decimals. The shortcut is off by about 30% of the largest gradient entry, and the error depends on how the padding fell, which makes training quietly noisier.

## Check yourself

1. A GPU holds 4 sequences of 512 tokens at once, and you want 256 sequences per step, using 8 GPUs. How many accumulation steps?

<details><summary>Answer</summary>

Sequences per step $= 4 \times \text{accumulation} \times 8 = 256$, so accumulation $= 8$. Tokens per step $= 256 \times 512 = 131{,}072$.
</details>

2. Packing wastes nothing, so why does anyone still pad?

<details><summary>Answer</summary>

For fine-tuning on examples such as (instruction, answer) pairs ([I18](18_instruction_tuning.md)), each example should stay whole and keep its own loss mask. Padding is also simpler when texts must never see each other. Packing is the norm for pre-training on long streams of text.
</details>

<details><summary>Going deeper: what a real recipe looks like</summary>

- Real runs log **tokens per step** (often 0.5–4 million for large models) and keep it fixed while changing the number of GPUs, so that runs stay comparable.
- With several GPUs, each computes its share of the micro-batches, and the gradients are averaged across GPUs ([A05](../3_advanced/05_distributed_training.md)). The token-count rule above applies across GPUs as well.
- Packed training sets are often *shuffled* at the block level, and long documents can be cut into blocks with a small overlap or an attention mask that stops at document boundaries.
</details>

---
[Course map](../../README.md) · Prev: [I18 · Instruction tuning (SFT)](18_instruction_tuning.md) · Next: [I20 · LoRA: fine-tuning with a few small matrices](20_lora.md)
