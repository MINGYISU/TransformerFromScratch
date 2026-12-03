"""GradCache (lesson A06): contrastive training with a big batch, but only a small chunk of activations in memory at a time."""
import torch
from models.example.embedder import embed, info_nce
from modules.memory import saved_activation_bytes

def clear_gradients(model):
    for p in model.parameters():
        p.grad = None

def full_batch_step(model, queries, positives, temperature=0.05, pooling='last'):
    """The normal way: one forward pass over the whole batch, keeping every activation. Leaves gradients in .grad. Returns the loss."""
    clear_gradients(model)
    loss = info_nce(embed(model, queries, pooling), embed(model, positives, pooling), temperature)
    loss.backward()
    return loss.item()

def grad_cache_step(model, queries, positives, chunk_size=2, temperature=0.05, pooling='last'):
    """The same gradients as full_batch_step, but never more than `chunk_size` texts of activations at once.
    1. forward every chunk WITHOUT keeping activations -> all embeddings (small: [B, E])
    2. compute the loss on those embeddings and backpropagate ONLY through the loss -> a gradient for each embedding (the 'cache')
    3. for each chunk: forward again WITH activations, and backpropagate the cached gradient into the model
    """
    def chunks(texts):
        return [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]

    clear_gradients(model)
    with torch.no_grad():                                                            # step 1
        q = torch.cat([embed(model, c, pooling) for c in chunks(queries)])
        p = torch.cat([embed(model, c, pooling) for c in chunks(positives)])
    q.requires_grad_(); p.requires_grad_()
    loss = info_nce(q, p, temperature)                                               # step 2
    loss.backward()                                                                  # fills q.grad and p.grad, touches no model weight

    for texts, reps in ((queries, q), (positives, p)):                               # step 3
        for i, c in enumerate(chunks(texts)):
            start = i * chunk_size
            out = embed(model, c, pooling)                                           # forward again, this time with activations
            out.backward(reps.grad[start:start + len(c)])                            # chain rule: d loss / d weights = (d loss / d embedding) x (d embedding / d weights)
    return loss.item()

def peak_activation_bytes(model, queries, positives, chunk_size=None, pooling='last'):
    """Bytes kept for backward at the worst moment: the whole batch, or one chunk."""
    def forward(texts):
        return saved_activation_bytes(lambda: embed(model, texts, pooling))[0]
    size = chunk_size or len(queries)
    return max(forward(queries[:size]), forward(positives[:size]))

def train_embedder_chunked(model, steps=200, batch_size=14, chunk_size=2, lr=1e-3, temperature=0.05, words=None, seed=0):
    """Like train_embedder (lesson I22), but each step uses grad_cache_step (chunk_size=None: ordinary full-batch step)."""
    import random
    from modules.optim import AdamW
    from models.example.embedder import make_typo, TRAIN_WORDS
    words = words or TRAIN_WORDS
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for _ in range(steps):
        batch = rng.sample(words, k=min(batch_size, len(words)))
        queries = [make_typo(w, rng) for w in batch]
        step = full_batch_step if chunk_size is None else (lambda m, q, p, **kw: grad_cache_step(m, q, p, chunk_size=chunk_size, **kw))
        history.append(step(model, queries, batch, temperature=temperature))
        opt.step()
    return history

if __name__ == '__main__':      # the numbers in lesson A06 (about 1 minute); also saved to gradcache_results.json
    import copy, random, statistics
    from models.example.train import train
    from models.example.embedder import typo_retrieval, TRAIN_WORDS, HELD_OUT
    from modules.results import save_results
    rows = {'batch 2, plain (small memory)': (2, None), 'batch 14 + GradCache, chunk 2 (small memory)': (14, 2), 'batch 14, plain (big memory)': (14, None)}
    saved = {name: [] for name in rows}
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed)
        base = train(steps=600, save_dir=None, verbose=False, seed=seed)
        for name, (b, c) in rows.items():
            m = copy.deepcopy(base)
            losses = train_embedder_chunked(m, steps=200, batch_size=b, chunk_size=c, seed=seed)
            saved[name].append({'seed': seed, 'recall@1 train words': typo_retrieval(m, TRAIN_WORDS)['recall@1'],
                                'recall@1 held-out words': typo_retrieval(m, HELD_OUT)['recall@1'], 'losses': losses})
    for name, runs in saved.items():
        print(f"{name:50s} train {statistics.mean(r['recall@1 train words'] for r in runs):.2f}  held-out {statistics.mean(r['recall@1 held-out words'] for r in runs):.2f}")
    save_results(__file__, saved)
