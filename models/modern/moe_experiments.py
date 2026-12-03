"""Mixture-of-experts on the fruit task (lesson A03): python -m models.modern.moe_experiments  (about 1 minute)."""
import random
import statistics
import torch
from modules.loss import cross_entropy
from modules.optim import AdamW, clip_grad_norm
from modules.moe import MoE
from models.example.train import get_train_batch, evaluate, FRUITS
from models.modern.model import ModernGPT

def make_moe_model(balance='none', n_routed=4, top_k=2, n_shared=0, embed_dim=32, hidden=None):
    # each expert is smaller, so the experts a token uses (top_k) cost about as much as one dense feed-forward layer
    hidden = hidden or int(8 * embed_dim / 3) // top_k
    factory = lambda: MoE(embed_dim, hidden, n_routed, top_k, n_shared, gate='softmax', balance=balance)
    return ModernGPT(max_seq_length=100, embed_dim=embed_dim, num_layers=2, num_heads=2, ffn_factory=factory)

def moe_layers(model):
    return [block.ffn for block in model.blocks.modules]

def train_moe(model, steps=400, batch_size=8, lr=3e-3, aux_coef=0.0, seed=0, losses: list=None):
    random.seed(seed); torch.manual_seed(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        x, y = get_train_batch(model.tokenizer, batch_size)
        logits = model(x)
        loss = cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0)
        if aux_coef:
            loss = loss + aux_coef * sum(layer.aux_loss for layer in moe_layers(model))
        opt.zero_grad(); loss.backward(); clip_grad_norm(model.parameters(), 1.0); opt.step()
        if losses is not None:
            losses.append(loss.item())
        for layer in moe_layers(model):
            if layer.balance == 'bias':
                layer.update_bias(0.01)
    return model

def usage(model):
    """Share of tokens each expert receives in layer 1, over all fruit words."""
    ids, _ = model.tokenizer.tokenize(FRUITS)
    with torch.no_grad():
        model(ids[:, :-1])
    counts = moe_layers(model)[0].last_counts
    return (counts / counts.sum()).tolist()

def letters_per_expert(model):
    """Which letters does each expert of layer 1 receive most often as its FIRST choice?"""
    from collections import Counter
    layer = moe_layers(model)[0]
    ids, _ = model.tokenizer.tokenize(FRUITS)
    inputs = ids[:, :-1]
    with torch.no_grad():
        x = model.encode(inputs)
        block = model.blocks.modules[0]
        x = x + block.attn(block.norm1(x))                       # what the feed-forward layer of block 1 sees
        first_choice = layer.router(block.norm2(x)).argmax(dim=-1)
    inverse = {i: c for c, i in model.tokenizer.vocabulary.items()}
    tally = [Counter() for _ in range(layer.n_routed)]
    for token, expert in zip(inputs.reshape(-1).tolist(), first_choice.reshape(-1).tolist()):
        if token != 0:
            tally[expert][inverse[token]] += 1
    return [''.join(letter for letter, _ in c.most_common(8)) for c in tally]

if __name__ == '__main__':      # the numbers in lesson A03; also saved to moe_experiments_results.json
    from modules.results import save_results
    saved = {}
    print(f"{'balancing':22} {'loss':>6}   share of tokens per expert (layer 1)")
    for name, balance, coef in [('none', 'none', 0.0), ('auxiliary loss', 'aux', 0.05), ('bias (DeepSeek-V3)', 'bias', 0.0)]:
        losses, shares, runs = [], [], []
        for seed in range(3):
            torch.manual_seed(seed)
            step_losses = []
            model = train_moe(make_moe_model(balance), aux_coef=coef, seed=seed, losses=step_losses)
            losses.append(evaluate(model)['loss']); shares.append(sorted(usage(model), reverse=True))
            runs.append({'seed': seed, 'eval loss': losses[-1], 'expert shares': shares[-1], 'losses': step_losses})
        saved[name] = runs
        mean_share = [statistics.mean(s[i] for s in shares) for i in range(4)]
        print(f'{name:22} {statistics.mean(losses):6.3f}   ' + ' '.join(f'{v:.2f}' for v in mean_share))
    save_results(__file__, saved)
