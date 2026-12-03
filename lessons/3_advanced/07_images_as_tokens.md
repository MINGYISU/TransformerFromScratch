# A07 · Images as tokens: a small vision transformer

**Track: 🔴 Advanced**

> In one sentence: cut the picture into square **patches**, turn each patch into a vector with one linear layer, and you have "tokens" that the very same transformer blocks can read, with two changes: the attention looks in **both** directions (no causal mask),
> and we need to **add the patch's position** by hand.

## Before we start: a quick recap

- **Tokens and embeddings** ([B11](../1_basic/11_token_embeddings.md)): a transformer reads a sequence of vectors, and does not care where they came from. For text, a table lookup gave them to us.
- **Masks** ([B14](../1_basic/14_masks.md)): a language model hides the future, so each token sees only the past. That is needed to *generate*. To *understand* a finished input there is no reason to hide anything.
- **Positions** ([B12](../1_basic/12_positional_embeddings.md), [I15](../2_intermediate/15_rope.md)): attention treats its input as a bag. Without position information, shuffling the tokens shuffles the output in the same way and nothing else changes.
- **The block** ([I17](../2_intermediate/17_modern_block.md)): RMSNorm, attention, SwiGLU, residuals. We reuse `ModernBlock` unchanged, except `causal=False`.

## The idea

**1. Patches.** A picture is a grid of pixels, too many to treat each as a token (a 224×224 image has 50,176 pixels, and attention costs $T^2$). So cut it into squares of $P \times P$ pixels. A 224×224 image with $P = 16$ gives $14 \times 14 = 196$ patches. Flatten each patch into a row of $P \cdot P \cdot 3$ numbers (3 colour channels): $16 \cdot 16 \cdot 3 = 768$.

**2. Embed.** A single linear layer maps every patch's row to a vector of size $E$. It plays the role of the token-embedding table. (It is a convolution with stride $P$, written the long way.)

**3. Add a [CLS] token and positions.** We want *one* vector for the whole image. So we put an extra learned token at the front, `[CLS]`, which attends to every patch and collects what it needs. After the last block, its output is the image's vector: the same idea as pooling at the `<EOS>` token ([I21](../2_intermediate/21_text_embeddings.md)), only the extra token is there from the start.
And we add a learned **position vector** to each token, since attention alone cannot tell which patch is top-left.

**4. Bidirectional attention.** No causal mask: every patch sees every other patch, in both directions. That is the whole difference between a "decoder" (GPT) and an "encoder" (ViT, BERT).

**5. A head.** For classification, one linear layer from the `[CLS]` output to the class scores. For embeddings, use the `[CLS]` vector itself (that is [A08](08_clip_embeddings.md)).

```
image [3, 12, 12]
  │ cut into 4×4 patches          9 patches
  │ flatten                        [9, 48]
  │ linear                         [9, E]
  │ put [CLS] in front, add positions   [10, E]
  │ blocks (no mask)               [10, E]
  │ take the [CLS] row             [E]
  └ head                           class scores
```

## By hand

Our images are 12×12 with 3 channels. With $P = 4$ that is $3 \times 3 = 9$ patches of $4 \cdot 4 \cdot 3 = 48$ numbers each. A linear layer to $E = 32$ has $48 \times 32 + 32 = 1568$ weights. Adding `[CLS]`, the sequence has $T = 10$ tokens, so attention builds a $10 \times 10$ table.
A *smaller* patch (say $P = 2$) gives 36 patches and a $37 \times 37$ table: more detail, and quadratically more attention cost. That trade-off is the main design choice of a ViT.

## Code

No real images: we draw our own. Each is 12×12, black, with one coloured shape (a square, a horizontal bar, a vertical bar or a diagonal line, in red, green or blue) at a random place plus a little noise. 12 classes, such as "red square". Code in
[`models/example/vit.py`](../../models/example/vit.py).

```python
import random
import torch
from models.example.vit import make_image, make_batch, patchify, TinyViT, train_classifier, accuracy, CLASSES

img = make_image('blue', 'diagonal', random.Random(3))
print(img.shape)                                                   # [3, 12, 12]
for row in (img[2] > 0.5).int().tolist():                          # the blue channel as text
    print(''.join('#' if v else '.' for v in row))
```

Cutting into patches is only shape bookkeeping, like multi-head attention ([I04](../2_intermediate/04_multi_head_attention.md)):

```python
def patchify(images, patch=4):                      # [B, C, H, W]
    B, C, H, W = images.shape
    x = images.view(B, C, H // patch, patch, W // patch, patch)     # split each side into (which patch, which pixel in it)
    x = x.permute(0, 2, 4, 3, 5, 1)                                 # [B, patch row, patch col, pixel row, pixel col, C]
    return x.reshape(B, (H // patch) * (W // patch), patch * patch * C)

print(patchify(img[None]).shape)                                    # [1, 9, 48]
```

The model, trimmed to its two important methods:

```python
class SketchViT:
    def features(self, images):
        x = self.patch_embed(patchify(images, self.patch))                  # [B, 9, E]   a linear layer on raw pixels
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)          # [B, 10, E]  [CLS] goes first
        x = x + self.pos_embed                                              # learned: one vector per position
        return self.norm(self.blocks(x))                                    # ModernBlock(causal=False, use_rope=False)

    def forward(self, images):
        return self.head(self.features(images)[:, 0])                       # the [CLS] row -> class scores
```

Positions are learned, as in GPT-2 ([B12](../1_basic/12_positional_embeddings.md)), because the grid is small and always the same size. (Larger ViTs often use 2-D variants, and RoPE works too.)

## Try it

Train on random images and test on new ones:

```python
torch.manual_seed(0)
model = TinyViT()
losses = train_classifier(model, steps=300)
print('loss', round(losses[0], 2), '->', round(losses[-1], 2))      # 2.8 -> about 0
print('accuracy on new images:', accuracy(model))                    # 1.0
print('parameters:', sum(p.numel() for p in model.parameters()))
```

That was easy: a shape is visible inside a patch, so even the patches alone almost tell the answer. To see what positions do, we need a task where **where** matters: a red square at a random place, and the label is the quarter of the picture it is in.

```python
from models.example.vit import make_quadrant_batch

for use_position in (True, False):
    torch.manual_seed(0)
    model = TinyViT(num_classes=4, use_position=use_position)
    train_classifier(model, steps=300, batch_fn=make_quadrant_batch)
    print('positions' if use_position else 'NO positions', accuracy(model, batch_fn=make_quadrant_batch))
```

3 seeds each (`python -m models.example.vit`), accuracy on new images:

| task | with positions | no positions |
|---|---|---|
| 12 classes (colour and shape) | 100% | 100% |
| which quarter is the square in? | **100%** | **35%** (chance is 25%) |

Without positions the model sees the same *set* of patches wherever they are, so it can only guess. A test in the repo proves it: swapping two patches of an image leaves the output of a position-less model exactly unchanged.
And patch size, on the 12-class task:

| patch size | patches | accuracy |
|---|---|---|
| 2 | 36 | 100% |
| 4 | 9 | 100% |
| 6 | 4 | 100% |
| 12 | 1 | 96% |

With a single patch the whole picture is one token, and there is no attention to do: it is a plain MLP on pixels, and it is almost as good on this tiny, easy task. On real photographs the picture is not decided by a few pixels, and the patches and attention matter much more.

## Check yourself

1. A 224×224 image, patch size 16. How many tokens does the transformer see, with `[CLS]`? How many with patch size 8?

<details><summary>Answer</summary>

$14^2 + 1 = 197$ tokens. With $P = 8$: $28^2 + 1 = 785$ tokens, 4× more tokens and about 16× more attention cost.
</details>

2. Why would a *causal* mask be a poor choice for an image classifier?

<details><summary>Answer</summary>

Patch 1 (the top-left corner) would see nothing but itself, and the order "left to right, top to bottom" means nothing about the picture. Only the last patch would see everything. With no reason to hide anything, we let all patches see all patches.
</details>

3. We never told the model that patch 1 is next to patch 2. How can it learn that?

<details><summary>Answer</summary>

From the data: it learns the position vectors together with everything else, so patches that often matter together end up with positions that attend to one another. It has to rediscover the 2-D grid from examples, one reason why ViTs need lots of data. A convolutional network has "neighbours" built in.
</details>

<details><summary>Going deeper</summary>

- **Encoder or decoder?** The same blocks, with and without the causal mask. BERT-style text encoders and ViT use no mask; GPT uses one. A model that must *generate* needs the mask. A model that must *summarise* an input does not.
- **Images as input to an LLM** (vision-language models): the patch vectors are projected to the language model's embedding size and placed in the token sequence among the text tokens, so the LLM reads "image tokens" like words. Our version of the trick, one vector per image trained against captions, is [A08](08_clip_embeddings.md).
- **Origin:** Dosovitskiy et al., 2020, *An Image is Worth 16x16 Words*.
</details>

---
[Course map](../../README.md) · Prev: [A06 · GradCache: big contrastive batches in small memory](06_gradcache.md) · Next: [A08 · CLIP: text and images in the same space](08_clip_embeddings.md)
