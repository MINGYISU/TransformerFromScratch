# A08 · CLIP: text and images in the same space

**Track: 🔴 Advanced**

> In one sentence: train an image encoder and a text encoder together so that a picture and its caption get vectors that point the same way, using the same contrastive loss as before, now read **in both directions**.
> Then "classify" a picture by asking which caption's vector is closest, with no class list built in.

## Before we start: a quick recap

- **InfoNCE** ([I22](../2_intermediate/22_contrastive_learning.md)): a table of similarities, matching pairs on the diagonal, cross-entropy over each row; the other items of the batch are the negatives; batches must not contain duplicates (false negatives); low temperature.
- **Text embedding** ([I21](../2_intermediate/21_text_embeddings.md)): one vector per text, taken from the `<EOS>` position and normalised to length 1.
- **Image tokens** ([A07](07_images_as_tokens.md)): a small ViT that turns a picture into one vector (the `[CLS]` output), also of length 1.
- **GradCache** ([A06](06_gradcache.md)): CLIP was trained with batches of 32,768 pairs. This is the way to fit such a batch.

## The idea

Two encoders, one space:

```
picture ──► image encoder (ViT) ──► vector v  ─┐
                                               ├─ cosine similarity
caption ──► text encoder (MyGPT) ─► vector t  ─┘
```

The training data are pairs (picture, caption). In a batch of $B$ pairs, build the $B \times B$ table of cosine similarities between every picture and every caption. The diagonal holds the true pairs. As in I22, cross-entropy over the rows asks:
*"given this picture, which caption is the right one?"*. But a table has columns too: cross-entropy over the columns asks *"given this caption, which picture is the right one?"* CLIP averages the two:

```math
\mathcal{L} = \tfrac{1}{2}\big(\mathcal{L}_{\text{image} \to \text{text}} + \mathcal{L}_{\text{text} \to \text{image}}\big)
```

Two different encoders, no shared weights, only a shared *space*, in which the pairs end up close.

**Zero-shot classification.** After training, there is no "class list" in the model. To classify a picture, write a caption for each candidate class ("a photo of a dog", "a photo of a cat", ...), embed them all, and pick the caption closest to the picture.
New classes are just new sentences: the labels are *text*, so the model can be pointed at categories it was never trained to separate.

**Two details of the real recipe.** CLIP learns the temperature $\tau$ as a parameter instead of fixing it. And the data are web captions, noisy and free, hundreds of millions of them: "scale beats labelling".

## By hand

Three pictures, three captions, the table of similarities (rows = pictures):

|  | "red square" | "blue hbar" | "green vbar" |
|---|---|---|---|
| picture 1 | **0.8** | 0.1 | 0.0 |
| picture 2 | 0.2 | **0.7** | 0.3 |
| picture 3 | 0.1 | 0.2 | **0.9** |

Rows say: picture 1 picks "red square" (✓), picture 2 picks "blue hbar" (✓), picture 3 picks "green vbar" (✓), so image→text accuracy is 3/3. Columns say: the best picture for "red square" is picture 1 (✓), for "blue hbar" it is picture 2 (✓), for "green vbar" it is picture 3 (✓).
The two readings need not agree. Change the middle row to $[0.2, 0.7, 0.95]$: picture 2 still picks "blue hbar" (row view ✓), but the column of "green vbar" now has its highest value (0.95) at picture 2, so text→image picks the wrong picture. Training on both directions fixes both kinds of mistake.

## Code

[`models/example/clip.py`](../../models/example/clip.py). The loss is two calls of the `info_nce` of I22, once on the table and once on its transpose:

```python
import random
import torch
from models.example.embedder import info_nce, embed as embed_text
from models.example.clip import build, train_clip, evaluate, predicted_captions, TRAIN_CAPTIONS, HELD_OUT, CAPTIONS

def clip_loss(images, texts, temperature=0.05):         # both [B, E], unit length, row i of each belongs together
    return (info_nce(images, texts, temperature) + info_nce(texts, images, temperature)) / 2
```

The training loop is I22's, with two models and with images made on the fly (no real images). The captions are `'red square'`, `'blue diagonal'`, ... (3 colours × 4 shapes = 12). A batch holds *different* captions only.

```python
for caption in CAPTIONS[:4]: print(caption)
```

**Held out on purpose.** Three combinations, `green square`, `blue diagonal`, `red hbar`, are never shown in training, neither as picture nor as caption, even though every colour and every shape appears in other combinations. This will test whether the model learned the *parts*.

## Try it

```python
image_model, text_model = build(seed=0)
print('before:', evaluate(image_model, text_model, TRAIN_CAPTIONS))      # about 0.1: chance is 1/12 = 0.08
losses = train_clip(image_model, text_model, steps=600, batch_size=9)
print('loss', round(losses[0], 2), '->', round(losses[-1], 2))
print('after: ', evaluate(image_model, text_model, TRAIN_CAPTIONS))
```

`evaluate` shows new pictures, never seen in training, and asks for the right caption among **all 12** (zero-shot classification), and the other way round (text→image).

The influence of the batch size, 3 seeds each (`python -m models.example.clip`), with 600 steps:

| batch size | image → text | text → image |
|---|---|---|
| untrained | 11% | 11% |
| 2 | 41% | 33% |
| 4 | 64% | 81% |
| 9 | **96%** | **100%** |

More negatives, a better space, as in I22. And the held-out combinations:

```python
for truth, guess in predicted_captions(image_model, text_model, HELD_OUT)[::20]:
    print(f'picture of "{truth}": the model says "{guess}"')
```

| held-out pictures (never seen) | |
|---|---|
| the model names exactly the right caption | **5%** |
| the **colour** of its caption is right | **94%** |
| the **shape** of its caption is right | 5% |

The model learned the colours as a feature it can reuse (94%), but it did not compose: for a "green square" it says "green" something, and the something is nearly always a *wrong* shape, because
the text encoder never had a reason to place the caption "green square" near anything (the caption was never in a pair), so the picture's nearest caption is a known one. The model has learned to match 9 pairs, not the idea of "colour + shape". Real CLIP models show a milder version of the same weakness: they are good at objects and bad at relations ("the cup is *left of* the plate").
The cure is data: more combinations, and **hard negatives** (captions that differ in one word).

Does the symmetric loss matter? In this tiny task, no: image→text only reached 98% (vs 96%) and 100% text→image. With very different data on the two sides it matters more.

## Check yourself

1. Why must the batch never contain two pictures with the same caption?

<details><summary>Answer</summary>

The second picture would count as a negative for the first caption, but it is a correct match. The loss would push apart a true pair (a false negative, see I22). With 12 captions and a batch of 9, we draw distinct captions. On web data duplicates are rare, but near-duplicates ("a dog", "a dog.") exist and add noise.
</details>

2. After training, we want to add a new class "yellow square" to the zero-shot classifier. What do we need?

<details><summary>Answer</summary>

Nothing but the caption "yellow square". The text encoder makes its vector, and the picture is classified by the nearest caption. But in *our* tiny model that would fail, as the held-out experiment shows: a text encoder trained on 9 captions has no idea where an unseen one should go. CLIP-scale training data is what makes this work in practice.
</details>

<details><summary>Going deeper</summary>

- **Learned temperature.** CLIP stores $\log(1/\tau)$ as a parameter, starting at $\tau = 0.07$, and trains it together with the encoders, clamped so it cannot become too sharp.
- **Large batches:** the paper used 32,768 pairs per step, spread over many GPUs: each GPU embeds its slice, an all-gather shares the embeddings, and the loss is computed on the full table ([A05](05_distributed_training.md), [A06](06_gradcache.md)). SigLIP replaces the softmax over the table with an independent yes/no per pair, which needs no global normalisation and scales more easily.
- **Vision-language models** that *talk* about images do not use CLIP's trick of a shared space at the end; they feed the image encoder's patch vectors into the language model as tokens (A07). CLIP-style training is often used to pre-train that image encoder.
- **Origin:** Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision*.
</details>

---
[Course map](../../README.md) · Prev: [A07 · Images as tokens: a small vision transformer](07_images_as_tokens.md) · Next: [A09 · Text generation as RL](09_text_generation_as_rl.md)
