"""DPO and its relatives (lesson A14), with a measurement of 'likelihood displacement': does the chosen answer really become MORE likely?"""
import random
import torch
from modules.optim import AdamW
from modules.rl import dpo_loss, ipo_loss, dpo_nll_loss, simpo_loss
from models.rl.common import frozen_copy, sequence_log_probs

def _lengths(model, ids):
    return (ids[:, 1:] != 0).sum(dim=1).float()                            # tokens of the answer, <EOS> included (prompt is 1 token)

def pair_log_probs(model, pairs):
    """(log p chosen, log p rejected, length chosen, length rejected) for all pairs; prompts have 1 token."""
    tok = model.tokenizer
    chosen, _ = tok.tokenize([c for _, c, _ in pairs])
    rejected, _ = tok.tokenize([r for _, _, r in pairs])
    return (sequence_log_probs(model, chosen, 1), sequence_log_probs(model, rejected, 1), _lengths(model, chosen), _lengths(model, rejected))

def train_preferences(model, pairs, loss: str='dpo', steps=200, batch_size=32, lr=1e-4, beta=0.5, alpha=1.0, gamma=0.5, seed=0):
    """loss: 'dpo' | 'ipo' | 'dpo+nll' | 'simpo'. Returns the model's change on ALL pairs:
    how much log p(chosen) and log p(rejected) moved, the share of pairs whose chosen answer became LESS likely, and the loss of every step."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    ref = frozen_copy(model)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        batch = rng.sample(pairs, k=min(batch_size, len(pairs)))
        lp_c, lp_r, len_c, len_r = pair_log_probs(model, batch)
        with torch.no_grad():
            ref_c, ref_r, _, _ = pair_log_probs(ref, batch)
        if loss == 'dpo':
            value = dpo_loss(lp_c, lp_r, ref_c, ref_r, beta)
        elif loss == 'ipo':
            value = ipo_loss(lp_c, lp_r, ref_c, ref_r, beta)
        elif loss == 'dpo+nll':
            value = dpo_nll_loss(lp_c, lp_r, ref_c, ref_r, beta, len_c, alpha)
        else:
            value = simpo_loss(lp_c, lp_r, len_c, len_r, beta, gamma)
        opt.zero_grad(); value.backward(); opt.step()
        losses.append(value.item())
    with torch.no_grad():
        lp_c, lp_r, _, _ = pair_log_probs(model, pairs)
        ref_c, ref_r, _, _ = pair_log_probs(ref, pairs)
    return {'chosen change': (lp_c - ref_c).mean().item(), 'rejected change': (lp_r - ref_r).mean().item(),
            'chosen got less likely': (lp_c < ref_c).float().mean().item(), 'losses': losses}

if __name__ == '__main__':      # the numbers in lesson A14 (about 4 minutes); also saved to dpo_variants_results.json
    import statistics
    from models.rl.common import load_model
    from models.rl.preferences import make_pairs, evaluate
    from modules.results import save_results
    configs = {'dpo': dict(loss='dpo'), 'ipo': dict(loss='ipo', beta=0.1), 'dpo+nll': dict(loss='dpo+nll'), 'simpo': dict(loss='simpo', beta=2.0, gamma=0.5)}
    saved = {}
    for lr in (1e-4, 1e-3):
        for name, kw in configs.items():
            runs = []
            for seed in range(3):
                random.seed(seed)
                policy = load_model()
                pairs = make_pairs(policy, 256, seed=seed)
                stats = train_preferences(policy, pairs, lr=lr, seed=seed, **kw)
                ev = evaluate(policy)
                runs.append({'seed': seed, **stats, 'r_per_word': ev['r_per_word'], 'real_fruit': ev['real_fruit']})
            saved[f'lr={lr:g} {name}'] = runs
            m = lambda k: statistics.mean(r[k] for r in runs)
            print(f"lr {lr:g} {name:8s} chosen {m('chosen change'):+.2f}  rejected {m('rejected change'):+.2f}  chosen-fell {m('chosen got less likely'):.2f}  r's {m('r_per_word'):.2f}  fruit {m('real_fruit'):.2f}")
    save_results(__file__, saved)
