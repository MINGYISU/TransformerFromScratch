"""Induction heads (lesson A16): a tiny attention-only transformer learns to COPY by looking up what followed the last time.

Data: L random tokens, then the same L tokens again:  r1 r2 ... rL r1 r2 ... rL.
The first half cannot be predicted (random: loss ln V). The second half can, but only by a circuit of two heads:
  layer 1 'previous-token head':  every token writes down which token came just before it.
  layer 2 'induction head':       at token r_j, find the earlier token whose predecessor is r_j (that is r_{j+1}'s position
                                  in the first half), and copy that token.
"""
import math
import random
import torch
from modules.module import Module, ModuleList, Parameter, Linear
from modules.function import softmax, rope_cos_sin, apply_rope
from modules.modern import RMSNorm

TRAIN_HALVES = (4, 5, 6, 7, 8, 10, 11, 12)       # the models only ever see repeats of these lengths ... (9 is missing on purpose)
TEST_HALF = 9                       # ... and are tested on one they never saw, so a fixed 'look 9 steps back' rule cannot work

def make_batch(n: int, rng: random.Random, vocab: int=24, half: int=12):
    """[n, 2*half] token ids: a random sequence of `half` tokens, repeated once."""
    first = torch.tensor([[rng.randrange(vocab) for _ in range(half)] for _ in range(n)])
    return torch.cat([first, first], dim=1)

class Head(Module):
    """One attention head that can report its attention pattern and be switched off (ablated)."""
    def __init__(self, embed_dim, head_dim, use_rope=True):
        super().__init__()
        self.embed_dim, self.head_dim, self.use_rope = embed_dim, head_dim, use_rope
        self.q, self.k, self.v = (Linear(embed_dim, head_dim, bias=False) for _ in range(3))
        self.out = Linear(head_dim, embed_dim, bias=False)
        self.ablate = False                                                   # when True, the head writes nothing
    def _param_keys(self): return ('q', 'k', 'v', 'out')
    def _config_keys(self): return ('embed_dim', 'head_dim', 'use_rope') + self._param_keys()
    def forward(self, x):
        T = x.shape[1]
        q, k = self.q(x), self.k(x)
        if self.use_rope:                                                     # rotate by position: scores then depend on the DISTANCE between tokens only
            cos, sin = rope_cos_sin(torch.arange(T), self.head_dim, base=100.0)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), -float('inf'))
        self.pattern = softmax(scores)                                        # [B, T, T], row t = how position t spreads its attention
        out = self.out(self.pattern @ self.v(x))
        return out * 0 if self.ablate else out

class InductionModel(Module):
    """Attention-only transformer: token + position embeddings, `num_layers` layers of `num_heads` heads, then a read-out.
    No MLPs, so every behaviour has to come from attention. Each layer's heads add into the residual stream."""
    def __init__(self, vocab=24, max_len=24, embed_dim=64, num_layers=2, num_heads=2, use_rope=True):
        super().__init__()
        self.vocab, self.max_len, self.embed_dim, self.num_layers, self.num_heads, self.use_rope = vocab, max_len, embed_dim, num_layers, num_heads, use_rope
        self.tok = Parameter(torch.randn(vocab, embed_dim) * 0.1)
        self.pos = Parameter(torch.randn(max_len, embed_dim) * 0.1)
        self.heads = ModuleList([Head(embed_dim, embed_dim // 2, use_rope) for _ in range(num_layers * num_heads)])   # layer l = heads [l*num_heads : (l+1)*num_heads]
        self.norm = RMSNorm(embed_dim)
        self.head = Linear(embed_dim, vocab, bias=False)
    def _param_keys(self): return ('tok', 'pos', 'heads', 'norm', 'head')
    def _config_keys(self): return ('vocab', 'max_len', 'embed_dim', 'num_layers', 'num_heads', 'use_rope') + self._param_keys()
    def forward(self, ids):
        x = self.tok[ids] + (0 if self.use_rope else self.pos[:ids.shape[1]])     # RoPE: no position vectors added
        heads = self._all_heads()
        for layer in range(self.num_layers):
            x = x + sum(h(self.norm(x)) for h in heads[layer * self.num_heads:(layer + 1) * self.num_heads])    # all heads of a layer read the same stream
        return self.head(self.norm(x))                                        # [B, T, vocab]
    def _all_heads(self): return list(self.heads.modules)

def next_token_losses(model, ids):
    """Loss of predicting token t+1 from the prefix up to t, for every t: [B, T-1]. Differentiable."""
    logits = model(ids[:, :-1])
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -logp.gather(-1, ids[:, 1:, None]).squeeze(-1)

def half_losses(model, ids, half: int=TEST_HALF):
    """(loss on the first copy, loss on the second copy). The second one is the one that falls if the model has learned to copy."""
    with torch.no_grad():
        per_position = next_token_losses(model, ids)
    return per_position[:, :half - 1].mean().item(), per_position[:, half - 1:].mean().item()

def train(model, steps=5000, batch_size=64, lr=1e-3, seed=0, log_every=50, vocab=24):
    from modules.optim import AdamW
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses, checkpoints = [], []
    for step in range(steps):
        ids = make_batch(batch_size, rng, vocab, rng.choice(TRAIN_HALVES))     # every batch has its own repeat length
        loss = next_token_losses(model, ids).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % log_every == 0 or step == steps - 1:
            first, second = half_losses(model, make_batch(256, random.Random(123), vocab, TEST_HALF), TEST_HALF)
            checkpoints.append({'step': step, 'first copy': first, 'second copy': second})
    return {'losses': losses, 'checkpoints': checkpoints}

def head_scores(model, ids, half: int=TEST_HALF):
    """For each head, two numbers averaged over the second copy:
    'previous-token': how much attention goes to the token just before (position t-1);
    'induction': how much goes to the position right AFTER the earlier copy of the current token (t-half+1).
    A head with a score near 1 does that job almost always."""
    with torch.no_grad():
        model(ids)
    T = ids.shape[1]
    scores = []
    for head in model._all_heads():
        p = head.pattern                                                      # [B, T, T]
        prev = torch.stack([p[:, t, t - 1] for t in range(half, T)]).mean().item()
        induct = torch.stack([p[:, t, t - half + 1] for t in range(half, T)]).mean().item()
        scores.append({'previous-token': prev, 'induction': induct})
    return scores

def ablation_losses(model, ids, half: int=TEST_HALF):
    """Second-copy loss with nothing removed, then with each head switched off on its own."""
    result = {'none': half_losses(model, ids, half)[1]}
    for i, head in enumerate(model._all_heads()):
        head.ablate = True
        result[f'head {i}'] = half_losses(model, ids, half)[1]
        head.ablate = False
    return result

if __name__ == '__main__':      # the numbers in lesson A16 (about 15 minutes); also saved to induction_results.json
    import statistics
    from modules.results import save_results
    test_ids = make_batch(256, random.Random(123), half=TEST_HALF)
    saved = {}
    for name, kw in [('2 layers, RoPE', dict(num_layers=2)), ('1 layer, RoPE', dict(num_layers=1)), ('2 layers, absolute positions', dict(num_layers=2, use_rope=False))]:
        runs = []
        for seed in range(3):
            torch.manual_seed(seed)
            model = InductionModel(**kw)
            history = train(model, seed=seed)
            first, second = half_losses(model, test_ids)
            runs.append({'seed': seed, 'first copy': first, 'second copy': second, 'head scores': head_scores(model, test_ids),
                         'ablation': ablation_losses(model, test_ids), **history})
        saved[name] = runs
        print(f"{name}: first copy {statistics.mean(r['first copy'] for r in runs):.2f}  second copy {statistics.mean(r['second copy'] for r in runs):.2f}  (random guessing = {math.log(24):.2f}, repeat length {TEST_HALF} never seen in training)")
        for r in runs:
            print('  seed', r['seed'], 'heads', [(round(s['previous-token'], 2), round(s['induction'], 2)) for s in r['head scores']], 'ablation', {k: round(v, 2) for k, v in r['ablation'].items()})
    save_results(__file__, saved)
