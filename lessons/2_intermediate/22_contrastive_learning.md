# I22 · Contrastive learning (InfoNCE)

**Track: 🟡 Intermediate**

> In one sentence: train an embedder with pairs of texts that belong together, and treat every *other* text in the batch as a wrong answer: a cross-entropy loss over a table of similarities
> (**InfoNCE**) pulls matching pairs together and pushes everything else apart.

## The idea

We want the vector of a misspelled word to be close to the vector of the right word, and far from other words. We have **pairs**: (`bannana`, `banana`), (`aple`, `apple`), ... but no labels for "far".
The trick is to get the negatives for free: in a batch of $B$ pairs, the match of query $i$ is positive $i$, and the other $B - 1$ positives are **negatives** for it.

Compute the similarity table between all queries and all positives, $\text{sim}_{ij} = \hat q_i \cdot \hat p_j$, a $B \times B$ matrix. The correct answer for row $i$ is column $i$ (the diagonal).
That is a classification problem, so we use [softmax](../1_basic/08_softmax.md) and [cross-entropy](../1_basic/09_cross_entropy.md):

```math
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{e^{\,\text{sim}_{ii}/\tau}}{\sum_{j=1}^{B} e^{\,\text{sim}_{ij}/\tau}}
```

$\tau$ is the **temperature** (compare [B19](../1_basic/19_temperature.md)): we divide the similarities by it before the softmax.

- **Small $\tau$** (0.01–0.05) magnifies small differences, so the loss concentrates on the hardest negatives, the ones that look most like the answer.
- **Large $\tau$** treats all negatives alike and gives a weak signal.

Two things matter a lot:

1. **Batch size.** More examples in the batch means more, and harder, negatives, so a better embedding. This is why embedding training likes huge batches (and why memory tricks like [GradCache, A06](../3_advanced/06_gradcache.md) exist).
2. **No duplicates in a batch.** If the same word appears twice, the second copy is a "negative" that is really a positive (a *false negative*), and the loss pushes the right answer away. Our code samples distinct words.

## By hand

Three pairs, temperature $\tau = 0.5$. The similarity table (rows = queries, columns = positives):

|  | $p_1$ | $p_2$ | $p_3$ |
|---|---|---|---|
| $q_1$ | **0.9** | 0.1 | 0.2 |
| $q_2$ | 0.2 | **0.8** | 0.1 |
| $q_3$ | 0.3 | 0.2 | **0.7** |

Row 1, divided by $\tau$: $[1.8, 0.2, 0.4]$. Softmax gives $e^{1.8} / (e^{1.8} + e^{0.2} + e^{0.4}) = 6.05 / 8.76 = 0.69$, so the loss of row 1 is $-\ln 0.69 = 0.37$.
Rows 2 and 3 give $0.44$ and $0.60$. The mean: **0.47**. Training pushes the diagonal up and the rest down, and the loss towards 0.

## Code

`info_nce` in [`models/example/embedder.py`](../../models/example/embedder.py). It really is cross-entropy over the similarity matrix:

```python
import torch
from modules.function import log_softmax

def info_nce(queries, positives, temperature=0.05):       # both [B, E], unit-length rows; row i matches row i
    sims = queries @ positives.T / temperature            # [B, B]
    return -log_softmax(sims).diagonal().mean()           # the correct "class" of row i is column i
```

The training loop is the usual one ([B17](../1_basic/17_next_token_training.md)): embed a batch of typos and the matching right words, compute the loss, step.

## Try it

First the table above:

```python
sims = torch.tensor([[0.9, 0.1, 0.2], [0.2, 0.8, 0.1], [0.3, 0.2, 0.7]])
print(-log_softmax(sims / 0.5).diagonal())               # [0.37, 0.44, 0.60]
print(info_nce(torch.eye(3), torch.eye(3), temperature=0.5))   # perfect embeddings still give > 0 at this temperature
```

Now train the fruit embedder. Six fruits are **held out**: never seen in training, only in the test.

```python
from models.example.train import train
from models.example.embedder import train_embedder, typo_retrieval, TRAIN_WORDS, HELD_OUT

torch.manual_seed(0)
model = train(steps=600, save_dir=None, verbose=False)

def recall(model):
    return typo_retrieval(model, TRAIN_WORDS)['recall@1'], typo_retrieval(model, HELD_OUT)['recall@1']

print('before: train words %.2f, held-out %.2f' % recall(model))
losses = train_embedder(model, steps=200, batch_size=8, temperature=0.05)
print('loss:', round(losses[0], 2), '->', round(losses[-1], 2))
print('after:  train words %.2f, held-out %.2f' % recall(model))
```

3 seeds each (`python -m models.example.embedder`), recall@1 with `<EOS>` pooling. Before training: 52% and 57%.

| batch size | words seen in training | held-out words |
|---|---|---|
| 2 | 72% | 68% |
| 4 | 83% | 76% |
| 8 | 92% | 80% |
| 14 (all training words) | 96% | 82% |

| temperature $\tau$ | words seen in training | held-out words |
|---|---|---|
| 0.01 | 91% | 77% |
| 0.05 | 92% | **80%** |
| 0.5 | 93% | 72% |
| 1.0 | 90% | 73% |

Each doubling of the batch brings more negatives and a better embedding, exactly as promised. A **low temperature generalises better** to the words that were never seen (80% vs 72%): it forces the embedding
to separate similar words, which is the skill we need. Mean pooling gets about the same (93% / 86%). The model learned to compare *spellings*, not just the words it trained on.

## Check yourself

1. At the very start, the model gives all words almost the same vector. What is the loss for a batch of 8?

<details><summary>Answer</summary>

All similarities are equal, so each row's softmax is uniform: probability $1/8$ for the right column. The loss is $\ln 8 = 2.08$, which is chance.
</details>

2. Why can a larger batch hurt in practice, even though it gives a better signal?

<details><summary>Answer</summary>

Memory: the activations of every example in the batch must be kept for the backward pass, and the similarity matrix grows as $B^2$. That limits the batch on one GPU, which motivates tricks like GradCache.
</details>

<details><summary>Going deeper</summary>

- **Hard negatives:** adding a few wrong-but-similar texts to each query (`bananas` for `banana`) makes the task harder and the embedding better.
- **Symmetric loss:** compute the loss from both directions (queries to positives *and* positives to queries) and average. For two different kinds of data, such as text and images, it is the standard ([A08](../3_advanced/08_clip_embeddings.md)).
- The same loss, with different pairs, trains search engines (question, passage), image-text models (image, caption) and code search (comment, function).
</details>

---
[Course map](../../README.md) · Prev: [I21 · Text embeddings and pooling](21_text_embeddings.md) · Next: [I23 · What is reinforcement learning?](23_what_is_rl.md)
