"""Probing (lesson A18): what does the model know at each layer, and does it USE it?

We reuse the language of lesson A17 (each token depends on the two before it) and a small trained model of it. At every position we read the hidden
vector after each layer and train a small classifier (a 'probe') to read a fact out of it:  what was the token 0, 1, 2, 3 steps back?
Then we change the hidden vectors (remove the direction a probe found) and see whether the model's own loss gets worse.
"""
import math
import torch
from modules.optim import AdamW
from models.example.scaling import Source, make_model, train, sequence_loss, VOCAB

def hidden_states(model, ids: torch.Tensor, edit=None):
    """The vector of every position at 5 moments: after the token embedding, after each of the 2 blocks, after the final norm.
    Returns a list of [B, T, E] tensors, and the model's logits [B, T, vocab].
    edit(layer_number, x) -> x' is applied just after moment `layer_number` and changes what the following layers see (None: no change)."""
    x = model.encode(ids)
    states = [x]
    if edit: x = edit(0, x)
    for i, block in enumerate(model.blocks.modules, start=1):
        x = block(x)
        states.append(x)
        if edit: x = edit(i, x)
    x = model.ln_f(x)
    states.append(x)
    return states, x @ model.token_embed.t()

LAYER_NAMES = ['embedding', 'after block 1', 'after block 2', 'final norm']

def probe_data(model, source: Source, layer: int, target: str, n_seq: int=3000, seed: int=7, first_position: int=4):
    """Features [S, E] (the hidden vector at positions first_position.. of fresh sequences) and labels [S] for a target:
    'back k' = the token k steps back (k = 0 is the current token);
    'likeliest next' = the single most probable next token according to the TRUE table (depends on the last two tokens together)."""
    ids = source.sample(n_seq, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        states, _ = hidden_states(model, ids)
    h = states[layer][:, first_position:]                                      # [B, T', E]
    T = ids.shape[1]
    positions = torch.arange(first_position, T)
    if target.startswith('back'):
        k = int(target.split()[1])
        labels = ids[:, positions - k]
    else:
        ctx = ids[:, positions - 1] * VOCAB + ids[:, positions]                # the last two tokens, as in the table
        labels = source.table[ctx].argmax(-1)
    return h.reshape(-1, h.shape[-1]), labels.reshape(-1), ids.shape[0]

def fit_probe(features, labels, n_sequences: int, hidden: int=0, steps: int=300, lr: float=1e-2, num_classes: int=VOCAB, seed: int=0):
    """Train a probe on the first 80% of the sequences and report its accuracy on the other 20% (new sequences, not just new positions).
    hidden = 0: a LINEAR probe (one matrix); hidden > 0: a small MLP probe (one hidden layer). Features are standardised first."""
    per_seq = len(features) // n_sequences
    cut = int(0.8 * n_sequences) * per_seq
    mean, std = features[:cut].mean(0), features[:cut].std(0) + 1e-6
    x = (features - mean) / std
    torch.manual_seed(seed)
    dim = x.shape[1]
    if hidden:
        probe = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, num_classes))
    else:
        probe = torch.nn.Linear(dim, num_classes)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(steps):                                                     # full-batch training: the data is small
        loss = torch.nn.functional.cross_entropy(probe(x[:cut]), labels[:cut])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        accuracy = (probe(x[cut:]).argmax(-1) == labels[cut:]).float().mean().item()
    return accuracy, probe, (mean, std)

def direction_removal(directions: torch.Tensor):
    """An edit that deletes the plane spanned by the given directions [k, E] from every hidden vector (a projection: x - P x)."""
    q, _ = torch.linalg.qr(directions.t())                                    # orthonormal basis of the span, [E, k]
    return lambda x: x - (x @ q) @ q.t()

def loss_with_edit(model, source: Source, layer: int, remove, n: int=512, seed: int=12345) -> float:
    """The model's own test loss when `remove` (a function on hidden vectors) is applied after moment `layer`."""
    ids = source.sample(n, generator=torch.Generator().manual_seed(seed))
    edit = lambda i, x: remove(x) if i == layer else x
    with torch.no_grad():
        _, logits = hidden_states(model, ids[:, :-1], edit)
    logp = logits[:, 1:] - torch.logsumexp(logits[:, 1:], dim=-1, keepdim=True)
    return -logp.gather(-1, ids[:, 2:, None]).squeeze(-1).mean().item()

if __name__ == '__main__':      # the numbers in lesson A18 (about 5 minutes); also saved to probing_results.json
    from modules.results import save_results
    torch.set_num_threads(1)                    # one thread: the same numbers on every run
    source = Source()
    torch.manual_seed(0)
    trained = make_model(48)
    history = train(trained, source, steps=6000, seed=0)
    torch.manual_seed(99)
    untrained = make_model(48)
    saved = {'model test loss': sequence_loss(trained, source.sample(512, generator=torch.Generator().manual_seed(12345))).item(), 'probes': []}
    print(f"trained model loss {saved['model test loss']:.3f}  (floor {source.entropy():.3f})")

    print('\nA. what can a LINEAR probe read from each layer? (accuracy on new sequences; chance = 1/32 = 0.03)')
    for target in ('back 0', 'back 1', 'back 2', 'back 3', 'likeliest next'):
        for name, model in (('trained', trained), ('untrained', untrained)):
            row = []
            for layer in range(len(LAYER_NAMES)):
                feats, labels, n = probe_data(model, source, layer, target)
                acc, _, _ = fit_probe(feats, labels, n)
                row.append(acc)
                saved['probes'].append({'target': target, 'model': name, 'layer': LAYER_NAMES[layer], 'probe': 'linear', 'accuracy': acc})
            print(f"{target:15s} {name:10s}" + ''.join(f'  {a:5.2f}' for a in row))
    print(' ' * 27 + ''.join(f'  {n[:5]:>5s}' for n in LAYER_NAMES))

    print("\nB. 'likeliest next' needs two tokens together: linear probe against a small MLP probe (trained model)")
    for layer in range(len(LAYER_NAMES)):
        feats, labels, n = probe_data(trained, source, layer, 'likeliest next')
        lin, _, _ = fit_probe(feats, labels, n)
        mlp, _, _ = fit_probe(feats, labels, n, hidden=128)
        saved['probes'].append({'target': 'likeliest next', 'model': 'trained', 'layer': LAYER_NAMES[layer], 'probe': 'mlp', 'accuracy': mlp})
        print(f'{LAYER_NAMES[layer]:15s} linear {lin:.2f}   MLP {mlp:.2f}')

    print("\nC. information present is not information used: remove the directions a probe found (after block 2), and see the model's own loss")
    layer = 2
    base = loss_with_edit(trained, source, layer, lambda x: x)
    saved['intervention'] = {'layer': LAYER_NAMES[layer], 'no change': base, 'removed': []}
    print(f'no change: {base:.3f}')
    for target in ('back 1', 'likeliest next'):
        feats, labels, n = probe_data(trained, source, layer, target)
        acc, probe, (mean, std) = fit_probe(feats, labels, n)
        probe_directions = probe.weight.detach() / std                         # [32, E]: one direction per class, in the original (un-standardised) coordinates
        for k in (2, 4, 8, 16):
            top = torch.linalg.svd(probe_directions, full_matrices=False)[2][:k]       # the k strongest directions the probe uses
            removed = loss_with_edit(trained, source, layer, direction_removal(top))
            typical = []
            for seed in range(5):
                g = torch.Generator().manual_seed(seed)
                picks = torch.randperm(len(feats), generator=g)[:k]
                typical.append(loss_with_edit(trained, source, layer, direction_removal(feats[picks] - feats.mean(0))))   # directions the hidden vectors really vary along
            saved['intervention']['removed'].append({'probe for': target, 'probe accuracy': acc, 'directions': k, 'loss without probe directions': removed, 'loss without typical directions (5 draws)': typical})
            print(f"{target:15s} (probe accuracy {acc:.2f})  remove {k:2d} directions: loss {removed:.3f}   typical directions {sum(typical) / 5:.3f}")
    save_results(__file__, saved)
