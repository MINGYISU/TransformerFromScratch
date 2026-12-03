"""Swap one modern piece at a time (lessons I14-I17): python -m models.modern.experiments  (about 1 minute)."""
import statistics
from models.example.train import train
from models.modern.model import ModernGPT

CONFIGS = {
    'classic: LayerNorm, position table, GELU': dict(norm='layer', position='learned', ffn='gelu'),
    '+ RMSNorm':                                dict(norm='rms', position='learned', ffn='gelu'),
    '+ RoPE':                                   dict(norm='layer', position='rope', ffn='gelu'),
    '+ SwiGLU':                                 dict(norm='layer', position='learned', ffn='swiglu'),
    'modern: all three':                        dict(norm='rms', position='rope', ffn='swiglu'),
}

RAW = {}      # every run's recorded losses (step, loss), saved to experiments_results.json by the main

def run(steps=300, seeds=5):
    rows = {}
    for name, kwargs in CONFIGS.items():
        losses = {}
        for seed in range(seeds):
            model = train(steps=steps, seed=seed, save_dir=None, verbose=False, eval_every=100, model_class=ModernGPT, **kwargs)
            RAW.setdefault(name, []).append(model.history)
            for record in model.history:
                losses.setdefault(record['step'], []).append(record['loss'])
        rows[name] = ({step: statistics.mean(v) for step, v in losses.items()}, sum(p.numel() for p in model.parameters()))
    return rows

def _save(experiment):
    from modules.results import save_results
    save_results(__file__, {name: {'seed_histories': h} for name, h in RAW.items()}, name=f'experiments_{experiment}_results.json')

def _main_swaps():
    print(f"{'':42} {'loss@100':>9} {'loss@200':>9} {'final':>7} {'params':>7}")
    for name, (loss, params) in run().items():
        steps = sorted(loss)
        print(f'{name:42} {loss[100]:9.2f} {loss[200]:9.2f} {loss[steps[-1]]:7.2f} {params:7d}')
    _save('modern_pieces')

def _main_attention():
    print(f"{'':32} {'loss@100':>9} {'final':>7} {'cache/token/layer':>18} {'params':>7}")
    for name, (l100, final, cache, params) in attention_variants().items():
        print(f'{name:32} {l100:9.2f} {final:7.2f} {cache:18d} {params:7d}')
    _save('attention_variants')

ATTENTION_CONFIGS = {   # 8 query heads of size 8 (embed_dim 64); how many numbers does the cache hold per token and layer?
    'multi-head (8 K/V heads)':      (dict(num_kv_heads=8), 2 * 8 * 8),
    'grouped-query (4 K/V heads)':   (dict(num_kv_heads=4), 2 * 4 * 8),
    'grouped-query (2 K/V heads)':   (dict(num_kv_heads=2), 2 * 2 * 8),
    'multi-query (1 K/V head)':      (dict(num_kv_heads=1), 2 * 1 * 8),
    'latent (latent 16 + rope 8)':   (dict(latent_dim=16), 16 + 8),
    'latent (latent 8 + rope 8)':    (dict(latent_dim=8), 8 + 8),
}

def attention_variants(steps=300, seeds=5):
    """Lessons A01 and A02: the same model with different attention layers. Returns {name: (loss at 100, final loss, cache, params)}."""
    rows = {}
    for name, (kwargs, cache) in ATTENTION_CONFIGS.items():
        losses = {}
        for seed in range(seeds):
            model = train(steps=steps, seed=seed, embed_dim=64, num_heads=8, save_dir=None, verbose=False, eval_every=100,
                          model_class=ModernGPT, **kwargs)
            RAW.setdefault(name, []).append(model.history)
            for record in model.history:
                losses.setdefault(record['step'], []).append(record['loss'])
        mean = {step: statistics.mean(v) for step, v in losses.items()}
        rows[name] = (mean[100], mean[max(mean)], cache, sum(p.numel() for p in model.parameters()))
    return rows

if __name__ == '__main__':
    import sys
    {'attention': _main_attention}.get(sys.argv[1] if len(sys.argv) > 1 else '', _main_swaps)()
