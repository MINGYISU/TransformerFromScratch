"""Reproduce every number in the lessons.

    python reproduce.py --list              what can be run, with the lessons it feeds and a time estimate
    python reproduce.py                     run everything (roughly an hour on one CPU)
    python reproduce.py gradcache clip      run only these experiments
    python reproduce.py --seeds-note        how seeds are used

Each experiment is a normal script (`python -m <module>`) that prints the table pasted into the lesson and, for most,
writes a JSON file next to it with the final numbers of every seed and the loss of every training step.
Run it from the folder of this file. Needs only the packages in the README (torch; transformers just for the tests).
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).parent

# name: (module, extra args, lessons it feeds, minutes, result files)
EXPERIMENTS = {
    'train':       ('models.example.train', [], 'B17, I08: the toy language model every other experiment starts from', 1, ['models/saved_models/MyGPT.pkl']),
    'experiments': ('models.example.experiments', [], 'I09: learning rate, batch size, optimizer, depth', 6, ['models/example/experiment_results.json']),
    'modern':      ('models.modern.experiments', [], 'I14-I17: RMSNorm, RoPE, SwiGLU one at a time', 2, ['models/modern/experiments_modern_pieces_results.json']),
    'attention':   ('models.modern.experiments', ['attention'], 'A01, A02: grouped-query and latent attention', 3, ['models/modern/experiments_attention_variants_results.json']),
    'moe':         ('models.modern.moe_experiments', [], 'A03: mixture of experts, load balancing', 2, ['models/modern/moe_experiments_results.json']),
    'lora':        ('models.example.lora_task', [], 'I20: LoRA ranks', 2, ['models/example/lora_task_results.json']),
    'embedder':    ('models.example.embedder', [], 'I21, I22: pooling, batch size and temperature', 3, ['models/example/embedder_results.json']),
    'gradcache':   ('models.example.gradcache', [], 'A06: GradCache', 2, ['models/example/gradcache_results.json']),
    'vit':         ('models.example.vit', [], 'A07: a small vision transformer', 2, ['models/example/vit_results.json']),
    'clip':        ('models.example.clip', [], 'A08: CLIP in miniature', 5, ['models/example/clip_results.json']),
    'rl':          ('models.rl.experiments', [], 'I24-I26, A09-A13: bandits, REINFORCE, RLHF, DPO, GRPO', 8, ['models/rl/rl_results.json']),
    'dpo_variants': ('models.rl.dpo_variants', [], 'A14: IPO, SimPO, likelihood displacement', 5, ['models/rl/dpo_variants_results.json']),
    'reasoning':   ('models.rl.reasoning', [], 'A15: thinking vs direct answers, pass@k, GRPO, distillation', 12, ['models/rl/reasoning_results.json']),
    'induction':   ('models.example.induction', [], 'A16: induction heads, ablation', 15, ['models/example/induction_results.json']),
    'scaling':     ('models.example.scaling', [], 'A17: loss vs model size, data and compute (runs in parallel; about 25 min on 8 cores)', 25, ['models/example/scaling_results.json']),
    'probing':     ('models.example.probing', [], 'A18: linear and MLP probes per layer, removing the directions a probe found', 10, ['models/example/probing_results.json']),
    'ddp':         ('models.example.ddp_demo', [], 'A05: a real two-process all-reduce (prints only)', 1, []),
}
ORDER = list(EXPERIMENTS)      # 'train' comes first: the saved model is loaded by the RL experiments and others

def show_list():
    print(f"{'name':14} {'~min':>4}  lessons / result files")
    for name, (module, args, lessons, minutes, files) in EXPERIMENTS.items():
        print(f'{name:14} {minutes:4d}  {lessons}')
        for f in files:
            print(f"{'':20}-> {f}")
    print(f"\ntotal about {sum(e[3] for e in EXPERIMENTS.values())} minutes. Times are rough (one CPU thread).")

def main(argv):
    if '--list' in argv:
        return show_list()
    if '--seeds-note' in argv:
        return print('Most experiments average seeds 0, 1 and 2 (the modern-pieces and attention comparisons use 5). Seeds are set inside each script, so a rerun on the same machine and library versions should give the same numbers; other versions or hardware may differ in the last digit.')
    chosen = [a for a in argv if not a.startswith('-')] or ORDER
    unknown = [c for c in chosen if c not in EXPERIMENTS]
    if unknown:
        sys.exit(f'unknown experiment(s): {unknown}. See: python reproduce.py --list')
    for name in [n for n in ORDER if n in chosen]:
        module, args, lessons, _, _ = EXPERIMENTS[name]
        print(f'\n=== {name}: {lessons}', flush=True)
        start = time.time()
        result = subprocess.run([sys.executable, '-m', module, *args], cwd=ROOT)
        print(f'=== {name}: {"done" if result.returncode == 0 else "FAILED"} in {time.time() - start:.0f} s', flush=True)
        if result.returncode:
            sys.exit(result.returncode)

if __name__ == '__main__':
    main(sys.argv[1:])
