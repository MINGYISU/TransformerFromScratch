# I21 · Text embeddings and pooling

**Track: 🟡 Intermediate**

> In one sentence: to search or compare texts, we turn each text into **one vector** by running it through a language model, **pooling** its per-token states into one,
> normalising it to length 1, and then comparing vectors with the dot product (cosine similarity).

## The idea

A language model outputs one vector per token. But for search ("find the document closest to my question"), clustering or deduplication we need **one vector per text**, such that
similar texts get vectors that point the same way. That is a **text embedding**.

Step 1: take the model's **hidden states**, the last vectors before the final "score every token" step ([B16](../1_basic/16_assemble_gpt.md)): shape `[B, T, E]`.
Step 2: **pool** them from $T$ vectors into one:

| pooling | which vector | when it makes sense |
|---|---|---|
| **last** | the state at the final `<EOS>` token | a causal model: that is the *only* position that has seen the whole text ([B14](../1_basic/14_masks.md)). Used by LLM-based embedders |
| **mean** | the average of all real tokens (padding is masked out) | the classic choice for encoders where every token sees every other |
| **first** (CLS) | the first token's state | BERT-style models trained for it. In a causal model it sees only itself: useless |

Step 3: **normalise** to length 1. Then the dot product of two embeddings equals their **cosine similarity**: 1 = same direction, 0 = unrelated, $-1$ = opposite.

```math
\text{sim}(a, b) = \frac{a \cdot b}{\lVert a \rVert \lVert b \rVert} = \hat{a} \cdot \hat{b}
```

To compare one query with $N$ candidates, one matrix product does it all: `queries @ candidates.T`.

## By hand

Two 2-D vectors, $a = (3, 4)$ and $b = (4, 3)$. Lengths are both 5, so $\hat a = (0.6, 0.8)$ and $\hat b = (0.8, 0.6)$, and $\hat a \cdot \hat b = 0.48 + 0.48 = 0.96$: almost the same direction.
Against $c = (-4, 3)$, $\hat c = (-0.8, 0.6)$: $\hat a \cdot \hat c = -0.48 + 0.48 = 0$: unrelated.

## Code

`embed` in [`models/example/embedder.py`](../../models/example/embedder.py):

```python
import torch

def embed(model, texts, pooling='last'):
    ids, mask = model.tokenizer.tokenize(texts)                       # <EOS> appended, right-padded; mask 1 = real
    h = model.ln_f(model.blocks(model.encode(ids)))                   # hidden states [B, T, E]
    if pooling == 'last':
        vec = h[torch.arange(len(texts)), mask.sum(dim=1) - 1]        # the <EOS> position of each text
    elif pooling == 'mean':
        vec = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)      # padding does not count
    else:
        vec = h[:, 0]                                                 # first token
    return vec / vec.norm(dim=-1, keepdim=True)                       # length 1
```

## Try it

Our task: **find the right fruit from a misspelled one**: `bannana` → `banana`. We rank all 20 fruits by cosine similarity and measure with the ranking metrics from [I01](01_metrics.md):
**recall@1** (is the right fruit first?) and **recall@3**.

```python
from models.example.train import train, FRUITS
from models.example.embedder import embed, typo_retrieval

torch.manual_seed(0)
model = train(steps=600, save_dir=None, verbose=False)

vectors = embed(model, ['apple', 'appel', 'banana'])
print((vectors @ vectors.T).detach())               # cosine similarities of 3 words (diagonal = 1). All are close to 1: the raw vectors share a big common part

for pooling in ('last', 'mean', 'first'):
    result = typo_retrieval(model, pooling=pooling)
    print(f"{pooling:6} recall@1 {result['recall@1']:.2f}   recall@3 {result['recall@3']:.2f}")
```

With the language model as it is, averaged over 3 seeds (`python -m models.example.embedder`), recall@1 is:

| pooling | fruit words | held-out fruit words |
|---|---|---|
| last (`<EOS>`) | 52% | 57% |
| mean | 68% | 64% |
| first | 62% | 8% |

(Chance is 5%. "Held-out" words are six fruits we use later for training.) Reading the table: **mean** is the best pooling here. **First** works only by looking at the first letter, as the
first token sees nothing else, and fails on the held-out words. **Last** has seen everything, but it is far from perfect: this model was trained to *predict the next letter*, and the state at `<EOS>` is tuned for
"which token comes after the end of this word", not for "what does this word look like". Its vectors were never asked to be similar for similar words.

The fix is to train the vectors for similarity directly: [I22](22_contrastive_learning.md).

## Check yourself

1. Why must padding be masked out of mean pooling?

<details><summary>Answer</summary>

Padding positions are not part of the text, and their states would be averaged in, so the same word would get a different embedding depending on how much padding its batch needed.
</details>

2. Why normalise to length 1?

<details><summary>Answer</summary>

Then only the *direction* counts, not how long the vector happens to be. The dot product equals the cosine similarity, which lies in $[-1, 1]$ and can be compared between any two texts.
</details>

<details><summary>Going deeper: real embedders</summary>

- **BERT-style** encoders let every token see every other token (no causal mask), so mean pooling or the first token works well.
- **LLM-based embedders** (E5-Mistral, GTE-Qwen) take a decoder-only model like ours and use last-token (`<EOS>`) pooling, and add an **instruction** in front of queries ("Instruct: find a matching fruit. Query: ...").
- The trained embeddings power search engines, retrieval for chatbots (RAG), and recommendation.
</details>

---
[Course map](../../README.md) · Prev: [I20 · LoRA: fine-tuning with a few small matrices](20_lora.md) · Next: [I22 · Contrastive learning (InfoNCE)](22_contrastive_learning.md)
