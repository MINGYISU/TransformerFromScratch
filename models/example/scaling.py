"""Scaling laws in miniature (lesson A17).

A language we can write down exactly: tokens from a small alphabet, where each token depends on the TWO before it (an order-2 Markov chain
with a sparse random table). Because we know the table, we know the best possible loss, the 'entropy' of the language: no model can go below it.
Then we measure how the loss above that floor falls as the model gets bigger (N parameters) and as the training set gets bigger (D sequences).
"""
import math
import random
import torch
from modules.optim import AdamW, warmup_cosine_lr
from models.modern.model import ModernGPT
from modules.module import Parameter

VOCAB, SEQ_LEN = 32, 32

class Source:
    """order-2 Markov chain: next token ~ table[previous two]. Each context allows only `choices` next tokens, with random probabilities."""
    def __init__(self, vocab=VOCAB, choices=6, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.vocab = vocab
        table = torch.zeros(vocab * vocab, vocab)
        for ctx in range(vocab * vocab):
            allowed = torch.randperm(vocab, generator=g)[:choices]
            probs = torch.rand(choices, generator=g) + 0.1                     # random weights, none too close to 0
            table[ctx, allowed] = probs / probs.sum()
        self.table = table                                                    # [vocab*vocab, vocab], rows sum to 1

    def sample(self, n: int, length: int=SEQ_LEN, generator: torch.Generator=None) -> torch.Tensor:
        """[n, length] token ids. The first two tokens are uniform; the rest follow the table."""
        ids = torch.randint(self.vocab, (n, 2), generator=generator)
        for _ in range(length - 2):
            ctx = ids[:, -2] * self.vocab + ids[:, -1]
            ids = torch.cat([ids, torch.multinomial(self.table[ctx], 1, generator=generator)], dim=1)
        return ids

    def entropy(self) -> float:
        """The best possible loss per token (in nats) for the tokens that have a full 2-token context: sum over contexts of
        P(context) * entropy of its row, where P(context) is the long-run share of time the chain spends in it."""
        V = self.vocab
        p = torch.full((V * V,), 1.0 / (V * V))
        T = torch.zeros(V * V, V * V)
        for a in range(V):                                                    # transition matrix over contexts: (a, b) -> (b, c)
            for b in range(V):
                T[a * V + b, b * V:(b + 1) * V] = self.table[a * V + b]
        for _ in range(200):
            p = p @ T
        row_entropy = -(self.table * torch.log(self.table.clamp_min(1e-12))).sum(dim=1)
        return float((p * row_entropy).sum())

def make_model(embed_dim: int, num_layers: int=2, num_heads: int=2, vocab: int=VOCAB):
    """A ModernGPT (lesson I17) with our own alphabet size. The output layer reuses the token embeddings, as in the course's models."""
    model = ModernGPT(max_seq_length=SEQ_LEN, embed_dim=embed_dim, num_layers=num_layers, num_heads=num_heads)
    model.vocab_size = vocab
    model.token_embed = Parameter(torch.randn(vocab, embed_dim) * 0.02)
    return model

def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())

def sequence_loss(model, ids: torch.Tensor) -> torch.Tensor:
    """Average next-token loss over the positions that have a full two-token context (targets 2, 3, ...). Differentiable."""
    logits = model(ids[:, :-1])[:, 1:]                                        # prediction for tokens 2.. from prefixes of length >= 2
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -logp.gather(-1, ids[:, 2:, None]).squeeze(-1).mean()

def heldout_loss(model, source: Source, n: int=512, seed: int=12345) -> float:
    ids = source.sample(n, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return sequence_loss(model, ids).item()

def train(model, source: Source, steps: int=2000, batch_size: int=32, lr: float=3e-3, seed: int=0, dataset: torch.Tensor=None, eval_every: int=100):
    """dataset=None: every step draws NEW sequences (so data is unlimited). Otherwise batches are drawn from this fixed [D, T] set (repeated epochs).
    Returns the training loss of every step and (step, test loss) checkpoints."""
    g = torch.Generator().manual_seed(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses, checkpoints = [], []
    for step in range(steps):
        if dataset is None:
            ids = source.sample(batch_size, generator=g)
        else:
            ids = dataset[torch.randint(len(dataset), (batch_size,), generator=g)]
        opt.lr = warmup_cosine_lr(step, lr, 50, total_steps=steps, min_lr=lr / 10)
        loss = sequence_loss(model, ids)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if (step + 1) % eval_every == 0:
            checkpoints.append({'step': step + 1, 'test loss': heldout_loss(model, source)})
    return {'losses': losses, 'checkpoints': checkpoints}

def fit_power_law(sizes, excess_losses):
    """Fit  excess = A * size^(-alpha)  by a straight line in log-log space. Returns (A, alpha)."""
    x = torch.log(torch.tensor(sizes, dtype=torch.float64))
    y = torch.log(torch.tensor(excess_losses, dtype=torch.float64))
    x_mean, y_mean = x.mean(), y.mean()
    slope = ((x - x_mean) * (y - y_mean)).sum() / ((x - x_mean) ** 2).sum()
    return math.exp((y_mean - slope * x_mean).item()), -slope.item()

WIDTHS = (8, 16, 24, 32, 48, 64, 96)
DATA_SIZES = (64, 256, 1024, 4096, 16384)
SIZE_STEPS, DATA_STEPS, DATA_WIDTH = 6000, 3000, 32

def block_means(values, block: int=10):
    """Average every `block` consecutive numbers (keeps the saved JSON small: the loss of every 10 steps instead of every step)."""
    return [sum(values[i:i + block]) / len(values[i:i + block]) for i in range(0, len(values), block)]

def run_size(width: int, seed: int) -> dict:
    torch.set_num_threads(1)
    source = Source()
    torch.manual_seed(seed)
    model = make_model(width)
    history = train(model, source, steps=SIZE_STEPS, seed=seed, eval_every=250)
    return {'width': width, 'parameters': count_parameters(model), 'seed': seed, 'test loss': heldout_loss(model, source),
            'losses (mean of every 10 steps)': block_means(history['losses']), 'checkpoints': history['checkpoints']}

def run_data(sequences: int, seed: int) -> dict:
    torch.set_num_threads(1)
    source = Source()
    torch.manual_seed(seed)
    dataset = source.sample(sequences, generator=torch.Generator().manual_seed(1000 + seed))
    model = make_model(DATA_WIDTH)
    history = train(model, source, steps=DATA_STEPS, seed=seed, dataset=dataset, eval_every=250)
    with torch.no_grad():
        train_loss = sequence_loss(model, dataset).item()
    best = min(c['test loss'] for c in history['checkpoints'])                # what you would get by stopping at the best moment
    return {'sequences': sequences, 'seed': seed, 'test loss': heldout_loss(model, source), 'best test loss': best, 'train loss': train_loss,
            'losses (mean of every 10 steps)': block_means(history['losses']), 'checkpoints': history['checkpoints']}

if __name__ == '__main__':      # the numbers in lesson A17 (about 25 minutes on 6 cores, runs in parallel); also saved to scaling_results.json
    import statistics
    from concurrent.futures import ProcessPoolExecutor
    from modules.results import save_results
    floor = Source().entropy()
    print(f'best possible loss (entropy of the language): {floor:.3f}   uniform guessing: {math.log(VOCAB):.3f}')
    import sys, json, pathlib
    old = pathlib.Path(__file__).with_name('scaling_results.json')
    reuse = 'data' in sys.argv[1:] and old.exists()          # `python -m models.example.scaling data`: redo only part B and keep part A from the saved file
    with ProcessPoolExecutor() as pool:
        size_runs = json.loads(old.read_text())['size'] if reuse else [pool.submit(run_size, w, seed) for w in WIDTHS for seed in range(3)]
        data_runs = [pool.submit(run_data, d, seed) for d in DATA_SIZES for seed in range(3)]
        size_runs = size_runs if reuse else [f.result() for f in size_runs]
        data_runs = [f.result() for f in data_runs]
    saved = {'entropy': floor, 'uniform': math.log(VOCAB), 'size': size_runs, 'data': data_runs}

    print('\nA. bigger models, unlimited data (6000 steps of 32 sequences)')
    sizes, excess = [], []
    for w in WIDTHS:
        runs = [r for r in size_runs if r['width'] == w]
        sizes.append(runs[0]['parameters']); excess.append(statistics.mean(r['test loss'] for r in runs) - floor)
        print(f"width {w:3d}  parameters {sizes[-1]:7d}  test loss {excess[-1] + floor:.3f}  above the floor {excess[-1]:.3f}")
    print('\nB. more data, one model (width 32, 3000 steps, repeated epochs)')
    for d in DATA_SIZES:
        runs = [r for r in data_runs if r['sequences'] == d]
        print(f"{d:5d} sequences  train loss {statistics.mean(r['train loss'] for r in runs):.3f}  test loss at the end {statistics.mean(r['test loss'] for r in runs):.3f}  at the best moment {statistics.mean(r['best test loss'] for r in runs):.3f}")
    A, alpha = fit_power_law(sizes[1:5], excess[1:5])
    saved['fit size'] = {'A': A, 'alpha': alpha, 'fitted on widths': list(WIDTHS[1:5])}
    print(f'\nexcess loss over the floor ~ {A:.3g} * N^-{alpha:.2f}   (fitted on widths {WIDTHS[1:5]})')
    save_results(__file__, saved)
