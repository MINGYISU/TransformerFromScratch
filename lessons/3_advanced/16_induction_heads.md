# A16 · Induction heads: how a transformer learns to copy

**Track: 🔴 Advanced**

> In one sentence: when a text repeats itself ("…Harry Potter… Harry →"), transformers continue it by a small circuit of **two attention heads in two different layers**: one head writes "my previous token was X" into every position, and a second head uses that note to find "the last time I saw this token, what came next?" and copies it.
> This is one of the first mechanisms inside a language model that people could fully read off the weights, and it is the engine behind in-context learning.

## Before we start: a quick recap

- **Attention** ([B13](../1_basic/13_attention.md)): every position makes a query, compares it with the keys of earlier positions, and copies a weighted mix of their values. The attention *pattern* (who looks at whom) is a table we can print.
- **The residual stream** ([B15](../1_basic/15_the_transformer_block.md)): every layer *adds* to the vector of each position, so a head in layer 2 can read what a head in layer 1 wrote.
- **RoPE** ([I15](../2_intermediate/15_rope.md)): positions enter only through the *distance* between query and key, never through a position vector.

## The idea

Take any sequence that repeats: `… A B … A →`. The model has never seen this exact text, yet it can bet that `B` comes next. How?

**Step 1, layer 1: the previous-token head.** Each position attends to the position just before it, and writes that token's identity into its own vector. After layer 1, the vector at `B` contains "I am `B`, and I follow `A`".

**Step 2, layer 2: the induction head.** At the last `A` the query says "find positions whose *previous token is `A`*". The key of the old `B` says exactly that, because of step 1. So the head attends to `B` and copies it to the output: the prediction is `B`.

**Why two layers are needed.** One layer can find an earlier `A` (match on content), but then it sees `A`, not what came *after* `A`, because that note ("my previous token was A") has not been written yet. The first layer exists to write it. Everything about this is checkable, which is what makes it a landmark: the circuit can be found by looking at attention patterns, and **switching a head off** (ablation) shows whether it matters.

*Why this matters.* Copying from earlier in the context is a large part of what language models do: repeating a name, continuing a code pattern, filling in a few-shot example. Olsson et al. (2022) argue that induction heads are the main source of in-context learning in small models, and that they form during one short period of training, when the loss curve bends.

## By hand

The sequence `5 7 2 | 5 7 2`. We want, at the second `5`, to predict `7`. With one-hot token vectors, the circuit is a few lines:

1. *Previous-token head:* position `t` receives the one-hot of token `t-1`. So the vectors say: [none, 5, 7, 2, 5, 7].
2. *Induction head:* the query at position `t` is the one-hot of the *current* token; the key at position `s` is the "previous token" note. The score is high when they match: at the 4th position (token 5), the only position whose note equals 5 is position 2 (token 7).
3. *Copy:* the head outputs the *token* at that position: 7.

## Code

[`models/example/induction.py`](../../models/example/induction.py): an **attention-only** transformer (no MLP, so every behaviour has to come from attention), with heads that remember their attention pattern and can be switched off.

```python
import torch

tokens = torch.tensor([5, 7, 2, 5, 7, 2])
V = 8
one_hot = torch.eye(V)[tokens]                                  # [6, V]

# layer 1, previous-token head: position t gets the one-hot of token t-1 (position 0 gets nothing)
previous = torch.cat([torch.zeros(1, V), one_hot[:-1]])

# layer 2, induction head: query = my own token, key = "my previous token was ...", value = my own token
scores = one_hot @ previous.T                                   # [6, 6]; scores[t, s] = 1 if token t equals the token before s
scores = scores.masked_fill(torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1), -1e9)    # nobody sees the future
pattern = torch.softmax(8 * scores, dim=-1)                     # sharpen: 8 is a 'temperature' that makes the match decisive
prediction = (pattern @ one_hot).argmax(-1)

print(pattern[3].round(decimals=2))                            # position 3 (the second 5): where does it look?
print(prediction)                                              # the guesses for the NEXT token at every position
```

Position 3 (the second `5`) puts all its attention on position 1: the one whose note says "my previous token was 5", and that position holds the `7`. The predictions at positions 3, 4, 5 are `7, 2, 5`, the correct continuations. Positions 0 to 2 have nothing to look up, so their guesses mean nothing.

The model in the file has to *discover* this on its own, from the next-token loss alone:

```python
import json, pathlib
saved = json.loads(pathlib.Path('models/example/induction_results.json').read_text())
for name, runs in saved.items():
    n = len(runs)
    print(f"{name:30s} second copy {sum(r['second copy'] for r in runs) / n:.2f}   first copy {sum(r['first copy'] for r in runs) / n:.2f}")
```

## Try it

**The task.** `r1 … rL r1 … rL`: random tokens (24 possible), then the same ones again. The first copy cannot be guessed (loss $\ln 24 = 3.18$). The second can, but only by looking back. We train on repeat lengths $L \in \{4,5,6,7,8,10,11,12\}$ and test on $L = 9$, which the model **never saw**, so "look back exactly 8 steps" is not a rule that works.

```bash
python -m models.example.induction     # about 15 minutes; results go to induction_results.json
```

Average of 3 seeds, 5000 steps of AdamW, 64 features per position, 2 heads per layer:

| model | loss on the first copy | loss on the second copy |
|---|---|---|
| 2 layers, RoPE | 3.50 | **0.42** |
| 1 layer, RoPE | 3.56 | 2.68 |
| 2 layers, absolute position vectors | 3.45 | 2.78 |

(The first-copy loss is a little *above* $\ln 24$ because the model, having learned to copy, is also over-confident where there is nothing to copy.)

- Two layers with relative positions solve it, as the circuit predicts, on a repeat length they never saw.
- **One layer cannot**, as argued above, however long you train.
- **Absolute position vectors** learn a table of "at position $t$ in a repeat of length $L$, look at position $t-L+1$", which is perfect for the lengths they saw and useless for $L=9$. Early in training they were as good as RoPE (loss 1.67 at step 1000 for seed 0); by the end they have *memorised* and gotten worse (2.37 at step 4950). **What a model learns depends on what the data lets it get away with.**

**Looking inside.** For each head: how much attention goes to the previous token (`prev`), and to the token after the earlier copy (`ind`), averaged over the second copy, then the loss when that head alone is switched off:

| head | seed 0 prev / ind | loss without it (seed 0) | seed 1 | seed 2 |
|---|---|---|---|---|
| layer 1, head 0 | 0.30 / 0.00 | 2.43 | 2.46 | 2.37 |
| layer 1, head 1 | 0.29 / 0.00 | 2.81 | 2.43 | 2.85 |
| layer 2, head 0 | 0.00 / 0.37 | 1.28 | 1.64 | 2.75 |
| layer 2, head 1 | 0.00 / 0.60 | 2.66 | 1.98 | 1.35 |
| *nothing switched off* | | *0.36* | *0.52* | *0.37* |

Layer 1 learned previous-token heads, layer 2 learned induction heads, in all three seeds. Switching off any one of the four raises the loss from about 0.4 to between 1.3 and 2.9: the circuit is made of parts, and each part matters. The scores are far from 1.0 (the head also spends attention elsewhere), so "an induction head" is a tendency, not a switch; the *ablation* is the stronger evidence.

**The curve.** The second-copy loss (mean of 3 seeds, 2 layers, RoPE) goes 3.6 → 2.5 (step 100) → 2.0 (500) → 1.5 (1000) → 0.8 (1500) → 0.4 (5000). In Olsson et al. the bend is sharp (the "phase change"); in this toy it is only a steady fall, with seed 2 lagging at step 1500 (1.69 vs 0.8 and 0.9). The sharp version needs bigger models and real text.

## Exercises

1. In the by-hand circuit, change the sequence to `5 7 2 5 9 2`, and ask what the induction head predicts after the **last** `2`, and after the second `5`.

<details><summary>Answer</summary>

After the second `5` it still says `7` (the first thing that followed a `5`), although this time `9` came next: the circuit says "do what happened last time", it does not know the repeat is inexact. After the final `2`, the earlier `2` was followed by `5`, so it predicts `5`.
</details>

2. Why does the loss on the **first** copy not go down with training?

<details><summary>Answer</summary>

The tokens are random, so there is nothing to learn about them: the best possible prediction is uniform, loss $\ln 24$. Only the repeat carries information. This is why the first copy works as a baseline for "how much is the model copying, and how much is it only getting better at language".
</details>

3. A single layer can *attend to the earlier `A`*. Why does that not predict `B`?

<details><summary>Answer</summary>

The value it copies from the earlier `A` is `A` itself (what that position knows is its own token and position). To get `B`, it would need to attend to `B`, and the only way to find `B` is "the token that comes after an `A`", a fact that has to be computed first, by another head in an earlier layer.
</details>

<details><summary>Going deeper</summary>

- **Olsson et al. (2022), "In-context learning and induction heads"** show the phase change in many real models and argue induction heads make most of the in-context learning in small models; the circuit view is from Elhage et al. (2021), "A mathematical framework for transformer circuits".
- **Fuzzy induction:** real heads match *similar* tokens, not identical ones, which is how a model continues a pattern like "translate: cat → chat, dog →".
- **More ablations:** replace "switch off" by "set to the average over the data" (mean ablation), which keeps the vectors in a typical range and avoids misleading results.
- **Related:** the attention pattern of an ordinary model on ordinary text is far messier than in this toy; the toy's value is that the answer is known.
- **Next:** how loss falls with size, data and compute: [A17 · Scaling laws](17_scaling_laws.md). A lesson on probing is not written yet.
</details>

---
[Course map](../../README.md) · Prev: [A15 · Reasoning models: thinking tokens, many tries, and RL on checkable answers](15_reasoning_models.md) · Next: [A17 · Scaling laws: how loss falls with model size, data and compute](17_scaling_laws.md)
