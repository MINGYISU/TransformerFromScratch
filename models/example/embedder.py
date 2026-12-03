"""Turning the fruit language model into a text embedder (lessons I21, I22, A06): one vector per word, so that words that
look alike get vectors that point the same way. Toy task: find the right fruit name from a misspelled one.
"""
import random
import string
import torch
from modules.function import log_softmax
from models.example.train import FRUITS

def hidden_states(model, ids):
    """Everything MyGPT does except the final 'score every token' step: [B, T, E]."""
    return model.ln_f(model.blocks(model.encode(ids)))

def embed(model, texts, pooling: str='last'):
    """texts -> one unit-length vector per text [B, E].
    'last': the hidden state at the <EOS> token (the only position of a causal model that has seen the whole text)
    'mean': the average over the real tokens (padding is masked out)
    'first': the hidden state of the first token (sees only itself in a causal model: a bad idea; kept to show why)
    """
    ids, mask = model.tokenizer.tokenize(texts)                    # <EOS> is appended; right-padded; mask 1 = real token
    h = hidden_states(model, ids)                                   # [B, T, E]
    if pooling == 'last':
        last = mask.sum(dim=1) - 1                                  # index of <EOS>
        vec = h[torch.arange(len(texts)), last]
    elif pooling == 'mean':
        vec = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
    else:
        vec = h[:, 0]
    return vec / vec.norm(dim=-1, keepdim=True)                     # unit length: dot product = cosine similarity

def make_typo(word: str, rng: random.Random) -> str:
    """Delete, replace, swap or insert one letter."""
    i = rng.randrange(len(word))
    op = rng.choice(['delete', 'replace', 'swap', 'insert'])
    if op == 'delete' and len(word) > 3:
        return word[:i] + word[i + 1:]
    if op == 'swap' and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == 'insert':
        return word[:i] + rng.choice(string.ascii_lowercase) + word[i:]
    return word[:i] + rng.choice(string.ascii_lowercase) + word[i + 1:]

def typo_retrieval(model, words=FRUITS, candidates=FRUITS, n_queries: int=200, pooling: str='last', seed: int=123) -> dict:
    """Find each misspelled word among the candidates by cosine similarity. Returns recall@1 and recall@3."""
    from modules.metrics import hit_at_k
    rng = random.Random(seed)
    truths = [rng.choice(words) for _ in range(n_queries)]
    queries = [make_typo(w, rng) for w in truths]
    with torch.no_grad():
        scores = embed(model, queries, pooling) @ embed(model, candidates, pooling).T          # [queries, candidates]
    targets = torch.tensor([candidates.index(w) for w in truths])
    return {'recall@1': hit_at_k(scores, targets, 1), 'recall@3': hit_at_k(scores, targets, 3)}

def info_nce(queries: torch.Tensor, positives: torch.Tensor, temperature: float=0.05) -> torch.Tensor:
    """Contrastive loss. queries, positives: [B, E] unit vectors; row i of `positives` is the match of row i of `queries`.
    Every other row in the batch is a negative. It is cross-entropy over the similarity matrix with the diagonal as the answer.
    """
    sims = queries @ positives.T / temperature                      # [B, B]
    return -log_softmax(sims).diagonal().mean()

HELD_OUT = ['banana', 'cherry', 'lemon', 'papaya', 'plum', 'guava']      # never seen while training the embedder
TRAIN_WORDS = [w for w in FRUITS if w not in HELD_OUT]

def train_embedder(model, steps: int=200, batch_size: int=8, lr: float=1e-3, temperature: float=0.05, pooling: str='last',
                   words=TRAIN_WORDS, seed: int=0, loss_fn=info_nce):
    """Contrastive training: (misspelled word, right word) pairs; the other words of the batch are the negatives.
    The batch holds DIFFERENT words (a repeated word would count as a wrong 'negative' of itself)."""
    from modules.optim import AdamW
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for step in range(steps):
        batch = rng.sample(words, k=min(batch_size, len(words)))
        queries = embed(model, [make_typo(w, rng) for w in batch], pooling)
        positives = embed(model, batch, pooling)
        loss = loss_fn(queries, positives, temperature)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return history

if __name__ == '__main__':      # the numbers in lessons I21 and I22 (about 2 minutes)
    import copy
    import statistics
    from models.example.train import train
    from modules.results import save_results
    SEEDS = range(3)
    saved = {}
    bases = {}
    for seed in SEEDS:
        torch.manual_seed(seed); random.seed(seed)
        bases[seed] = train(steps=600, save_dir=None, verbose=False, seed=seed)

    def score(model, pooling):
        return (typo_retrieval(model, TRAIN_WORDS, pooling=pooling)['recall@1'], typo_retrieval(model, HELD_OUT, pooling=pooling)['recall@1'])

    def report(name, results, losses=None):
        saved[name] = {'recall@1 (train words, held-out words) per seed': results, 'losses per seed': losses}
        print(f'{name:30} words seen in training {statistics.mean(r[0] for r in results):.2f}   held-out words {statistics.mean(r[1] for r in results):.2f}')

    for pooling in ('last', 'mean', 'first'):
        report(f'before training, {pooling}', [score(bases[s], pooling) for s in SEEDS])
    def trained(label, pooling='last', **kwargs):
        results, all_losses = [], []
        for seed in SEEDS:
            model = copy.deepcopy(bases[seed])
            torch.manual_seed(seed)
            all_losses.append(train_embedder(model, seed=seed, pooling=pooling, **kwargs))
            results.append(score(model, pooling))
        report(label, results, all_losses)
    trained('trained, last')
    trained('trained, mean', pooling='mean')
    for batch_size in (2, 4, 8, 14):
        trained(f'trained, last, batch {batch_size}', batch_size=batch_size)
    for temperature in (0.01, 0.05, 0.5, 1.0):
        trained(f'trained, last, T = {temperature}', temperature=temperature)
    save_results(__file__, saved)
