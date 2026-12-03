"""CLIP in miniature (lesson A08): an image encoder (the ViT of lesson A07) and a text encoder (MyGPT) trained so that a picture
and its caption get vectors that point the same way. Same loss as lesson I22, now in both directions.
"""
import random
import torch
from modules.function import log_softmax
from models.example.model import MyGPT
from models.example.embedder import embed as embed_text, info_nce
from models.example.vit import TinyViT, make_image, SHAPES, COLORS

CAPTIONS = [f'{c} {s}' for c in COLORS for s in SHAPES]                  # 12 captions: 'red square', 'blue diagonal', ...
HELD_OUT = ['green square', 'blue diagonal', 'red hbar']                  # the pictures AND captions of these combinations are never shown in training
TRAIN_CAPTIONS = [c for c in CAPTIONS if c not in HELD_OUT]

def clip_loss(images, texts, temperature=0.05):
    """images, texts: [B, E] unit vectors, row i of each belongs together. Cross-entropy in BOTH directions, averaged."""
    return (info_nce(images, texts, temperature) + info_nce(texts, images, temperature)) / 2     # the table is read by rows and by columns

def make_pairs(captions, rng):
    """One fresh synthetic picture for each caption."""
    return torch.stack([make_image(*c.split(), rng) for c in captions]), list(captions)

def build(seed=0, embed_dim=32):
    torch.manual_seed(seed)
    return TinyViT(embed_dim=embed_dim), MyGPT(max_seq_length=30, embed_dim=embed_dim, num_layers=2, num_heads=2)

def train_clip(image_model, text_model, steps=600, batch_size=9, lr=2e-3, temperature=0.05, loss_fn=clip_loss, seed=0, captions=TRAIN_CAPTIONS):
    """Each batch holds DIFFERENT captions (two 'red square' pictures in one batch would be false negatives of each other, lesson I22)."""
    from modules.optim import AdamW
    rng = random.Random(seed)
    params = list(image_model.parameters()) + list(text_model.parameters())
    opt = AdamW(params, lr=lr, weight_decay=0.0)
    history = []
    for _ in range(steps):
        batch = rng.sample(captions, k=min(batch_size, len(captions)))
        images, texts = make_pairs(batch, rng)
        loss = loss_fn(image_model.embed(images), embed_text(text_model, texts), temperature)
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return history

def predicted_captions(image_model, text_model, captions, candidates=CAPTIONS, n_per_caption=20, seed=999):
    """(true caption, best candidate caption) for fresh pictures of each caption."""
    rng = random.Random(seed)
    truths = [c for c in captions for _ in range(n_per_caption)]
    images = torch.stack([make_image(*c.split(), rng) for c in truths])
    with torch.no_grad():
        best = (image_model.embed(images) @ embed_text(text_model, candidates).T).argmax(dim=1)
    return list(zip(truths, [candidates[i] for i in best]))

def evaluate(image_model, text_model, captions, candidates=CAPTIONS, n_per_caption=20, seed=999):
    """Zero-shot classification: for new pictures of `captions`, find the best caption among `candidates`.
    Returns image->text recall@1 and text->image recall@1 (is the best picture, among all of them, of the right kind?)."""
    from modules.metrics import hit_at_k
    rng = random.Random(seed)
    truths = [c for c in captions for _ in range(n_per_caption)]
    images = torch.stack([make_image(*c.split(), rng) for c in truths])
    with torch.no_grad():
        scores = image_model.embed(images) @ embed_text(text_model, candidates).T          # [images, captions]
    i2t = hit_at_k(scores, torch.tensor([candidates.index(c) for c in truths]), 1)
    # text -> image: each caption retrieves among all the pictures; correct if the top picture shows that caption
    top = scores.argmax(dim=0)                                                             # best picture for each candidate caption
    t2i = sum(truths[top[candidates.index(c)]] == c for c in captions) / len(captions)
    return {'image->text': i2t, 'text->image': t2i}

if __name__ == '__main__':      # the numbers in lesson A08 (about 4 minutes); also saved to clip_results.json
    import statistics
    from modules.results import save_results
    saved = {}
    def run(label, **kw):
        runs = []
        for seed in range(3):
            vm, tm = build(seed)
            losses = train_clip(vm, tm, seed=seed, **kw)
            e = evaluate(vm, tm, TRAIN_CAPTIONS)
            pairs = predicted_captions(vm, tm, HELD_OUT)
            runs.append({'seed': seed, 'seen image->text': e['image->text'], 'seen text->image': e['text->image'],
                         'held-out exact': statistics.mean(t == p for t, p in pairs),
                         'held-out colour right': statistics.mean(t.split()[0] == p.split()[0] for t, p in pairs),
                         'held-out shape right': statistics.mean(t.split()[1] == p.split()[1] for t, p in pairs), 'losses': losses})
        saved[label] = runs
        m = lambda k: statistics.mean(r[k] for r in runs)
        print(f"{label:22s} seen {m('seen image->text'):.2f}  text->image {m('seen text->image'):.2f} | held-out combos: right {m('held-out exact'):.2f}, colour right {m('held-out colour right'):.2f}, shape right {m('held-out shape right'):.2f}")
    run('untrained', steps=0)
    for b in (2, 4, 9):
        run(f'batch {b}', batch_size=b)
    run('image->text loss only', loss_fn=lambda i, t, tau: info_nce(i, t, tau))
    save_results(__file__, saved)
