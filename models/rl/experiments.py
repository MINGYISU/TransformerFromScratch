"""All the numbers and curves behind the reinforcement-learning lessons (I11-I15, A01-A05).
Run:  python -m models.rl.experiments        (about 3 minutes on a laptop CPU)
Writes models/rl/rl_results.json (plotted by lessons/figures/make_figures.py) and prints the tables used in the lessons.
"""
import copy
import json
import pathlib
import statistics
import time
import torch
from models.example.train import train, PROMPTS
from models.rl.bandit import Bandit, epsilon_greedy, ucb, thompson, reinforce_bandit
from models.rl.common import load_model, sample, is_fruit
from models.rl.preferences import make_pairs, evaluate, score, FIRST_LETTERS
from models.rl.reward_model import train_reward_model, pair_accuracy, best_of_n
from models.rl.rl_text import rl_train
from models.rl.sft import sft, follows_instructions
from models.rl.dpo import train_dpo

OUT = pathlib.Path(__file__).parent / 'rl_results.json'
SEEDS = [0, 1, 2]
BANDIT_SEEDS = range(20)

def mean(xs):
    return statistics.mean(xs)

def average_curves(curves):
    return [mean(values) for values in zip(*curves)]

def half_trained_model():
    """A model trained just long enough to spell some fruit names (about 40% right)."""
    return train(steps=200, save_dir=None, verbose=False, eval_every=0)

def spelling(model, prompts):
    torch.manual_seed(1)
    _, words = sample(model, prompts * 10)
    return sum(map(is_fruit, words)) / len(words)

def bandits():
    curves, totals = {}, {}
    methods = {
        'greedy (ε = 0)': lambda s: epsilon_greedy(Bandit(seed=s), epsilon=0.0, seed=s),
        'ε-greedy (ε = 0.1)': lambda s: epsilon_greedy(Bandit(seed=s), epsilon=0.1, seed=s),
        'ε-greedy (ε = 0.3)': lambda s: epsilon_greedy(Bandit(seed=s), epsilon=0.3, seed=s),
        'UCB': lambda s: ucb(Bandit(seed=s)),
        'Thompson sampling': lambda s: thompson(Bandit(seed=s), seed=s),
        'REINFORCE (lesson I13)': lambda s: reinforce_bandit(Bandit(seed=s), lr=0.3, seed=s),
    }
    for name, run in methods.items():
        runs = [run(s)['rewards'] for s in BANDIT_SEEDS]
        cumulative = [[sum(r[:t + 1]) / (t + 1) for t in range(len(r))] for r in runs]
        curves[name] = average_curves(cumulative)
        totals[name] = mean([sum(r) / len(r) for r in runs])
    return {'curves': curves, 'average_reward': totals, 'best_possible': 0.7}

def baseline_effect():
    """REINFORCE on machines that also pay a 1-coin bonus on every pull: all rewards are positive."""
    result = {}
    for baseline in (True, False):
        runs = [reinforce_bandit(Bandit(bonus=1.0, seed=s), steps=300, lr=0.1, baseline=baseline, seed=s)
                for s in BANDIT_SEEDS]
        p_best = [[probs[2] for probs in r['probs']] for r in runs]
        final = [p[-1] for p in p_best]
        result['with baseline' if baseline else 'no baseline'] = {
            'p_best_runs': p_best, 'final_mean': mean(final), 'final_std': statistics.stdev(final),
            'failed_runs': sum(p < 0.5 for p in final)}
    return result

def reinforce_text():
    runs = []
    for seed in SEEDS:
        model = half_trained_model()
        before = spelling(model, FIRST_LETTERS)
        history = rl_train(model, lambda words: [is_fruit(w) for w in words], steps=150, seed=seed)
        runs.append({'before': before, 'after': spelling(model, FIRST_LETTERS),
                     'curve': [h['reward'] for h in history], 'steps': [h['step'] for h in history],
                     'words': history[-1]['words']})
    return {'before': mean([r['before'] for r in runs]), 'after': mean([r['after'] for r in runs]),
            'curve': average_curves([r['curve'] for r in runs]), 'steps': runs[0]['steps'], 'words': runs[0]['words']}

def instruction_tuning():
    model = load_model()
    before = {'follows': follows_instructions(model), 'spelling': spelling(model, FIRST_LETTERS)}
    history = sft(model, steps=500)
    after = {'follows': follows_instructions(model), 'spelling': spelling(model, FIRST_LETTERS)}
    examples = {c: sample(model, [f'{c}:'] * 4)[1] for c in ('red', 'yellow', 'purple')}
    return {'before': before, 'after': after, 'history': history, 'examples': examples}

def preferences_and_rewards():
    base = load_model()
    train_pairs, test_pairs = make_pairs(base, 256, seed=0), make_pairs(base, 256, seed=1)
    rm = train_reward_model(base, train_pairs)
    probe = ['apple', 'kiwi', 'orange', 'pear', 'cherry', 'berry', 'cherrry', 'rrrrrr']
    with torch.no_grad():
        probe_scores = dict(zip(probe, rm.score(probe).tolist()))
    best_of = {}
    for n in (1, 4, 16):
        torch.manual_seed(1)
        words = best_of_n(base, rm, FIRST_LETTERS * 10, n=n)
        best_of[n] = score(words)
    return rm, train_pairs, {
        'n_pairs': len(train_pairs), 'example_pairs': train_pairs[:6],
        'train_accuracy': pair_accuracy(rm, train_pairs), 'test_accuracy': pair_accuracy(rm, test_pairs),
        'probe_scores': probe_scores, 'best_of_n': best_of}

def rlhf(rm):
    reward = lambda words: rm.score(words).detach()
    result = {'base': evaluate(load_model())}
    for beta in (0.0, 0.05, 0.2, 1.0):
        runs = []
        for seed in SEEDS:
            policy = load_model()
            start = time.time()
            history = rl_train(policy, reward, steps=200, beta=beta, seed=seed)
            runs.append({**evaluate(policy), 'kl': history[-1]['kl'], 'seconds': time.time() - start})
        result[beta] = {k: mean([r[k] for r in runs]) for k in ('r_per_word', 'real_fruit', 'kl', 'seconds')}
        result[beta]['words'] = runs[0]['words']
    return result

def dpo(pairs):
    result = {}
    for lr in (1e-4, 3e-4, 1e-3):
        runs = []
        for seed in SEEDS:
            policy = load_model()
            start = time.time()
            history = train_dpo(policy, pairs, steps=200, beta=0.5, lr=lr, seed=seed)
            runs.append({**evaluate(policy), 'margin': history[-1]['margin'], 'seconds': time.time() - start})
        result[lr] = {k: mean([r[k] for r in runs]) for k in ('r_per_word', 'real_fruit', 'margin', 'seconds')}
        result[lr]['words'] = runs[0]['words']
    return result

def grpo():
    fruit_reward = lambda words: [is_fruit(w) for w in words]
    settings = {'REINFORCE (batch baseline)': {}, 'GRPO (group of 8)': {'group_size': 8},
                'GRPO + KL (β = 0.05)': {'group_size': 8, 'beta': 0.05}}
    half = half_trained_model()
    result = {'before': spelling(half, PROMPTS)}
    for name, kwargs in settings.items():
        runs = []
        for seed in SEEDS:
            model = copy.deepcopy(half)
            history = rl_train(model, fruit_reward, steps=150, prompts=PROMPTS, seed=seed, **kwargs)
            runs.append({'after': spelling(model, PROMPTS), 'curve': [h['reward'] for h in history],
                         'kl': history[-1]['kl']})
        result[name] = {'after': mean([r['after'] for r in runs]), 'kl': mean([r['kl'] for r in runs]),
                        'curve': average_curves([r['curve'] for r in runs])}
    result['steps'] = [h['step'] for h in history]
    return result

def main():
    start = time.time()
    results = {'bandits': bandits(), 'baseline_effect': baseline_effect()}
    print(f'bandits done ({time.time() - start:.0f}s)')
    results['reinforce_text'] = reinforce_text()
    results['instruction_tuning'] = instruction_tuning()
    rm, pairs, results['reward_model'] = preferences_and_rewards()
    print(f'sft + reward model done ({time.time() - start:.0f}s)')
    results['rlhf'] = rlhf(rm)
    results['dpo'] = dpo(pairs)
    results['grpo'] = grpo()
    print(f'all done ({time.time() - start:.0f}s)')
    OUT.write_text(json.dumps(results, indent=1, default=str))

    print('\nBandits: average reward per pull (best possible 0.70)')
    for name, value in results['bandits']['average_reward'].items():
        print(f'| {name} | {value:.2f} |')
    print('\nBaseline effect (bonus = 1):')
    for name, r in results['baseline_effect'].items():
        print(f"| {name} | {r['final_mean']:.2f} ± {r['final_std']:.2f} | {r['failed_runs']} / 20 |")
    r = results['reinforce_text']
    print(f"\nREINFORCE on text: spelling {r['before']:.2f} -> {r['after']:.2f}  {r['words']}")
    r = results['instruction_tuning']
    print(f"\nSFT: before {r['before']}  after {r['after']}  {r['examples']}")
    r = results['reward_model']
    print(f"\nReward model: train acc {r['train_accuracy']:.2f}, test acc {r['test_accuracy']:.2f}")
    print({k: round(v, 2) for k, v in r['probe_scores'].items()})
    for n, s in r['best_of_n'].items():
        print(f"| best of {n} | {s['r_per_word']:.2f} | {s['real_fruit']:.0%} |")
    print('\nRLHF:')
    b = results['rlhf']['base']
    print(f"| before RL | {b['r_per_word']:.2f} | {b['real_fruit']:.0%} | 0 | {' '.join(b['words'])} |")
    for beta in (0.0, 0.05, 0.2, 1.0):
        r = results['rlhf'][beta]
        print(f"| {beta} | {r['r_per_word']:.2f} | {r['real_fruit']:.0%} | {r['kl']:.1f} | {r['seconds']:.1f}s | {' '.join(r['words'])} |")
    print('\nDPO (beta 0.5):')
    for lr in (1e-4, 3e-4, 1e-3):
        r = results['dpo'][lr]
        print(f"| {lr} | {r['r_per_word']:.2f} | {r['real_fruit']:.0%} | {r['seconds']:.1f}s | {' '.join(r['words'])} |")
    print('\nGRPO:')
    print(f"before {results['grpo']['before']:.2f}")
    for name in ('REINFORCE (batch baseline)', 'GRPO (group of 8)', 'GRPO + KL (β = 0.05)'):
        r = results['grpo'][name]
        print(f"| {name} | {r['after']:.2f} | {r['kl']:.2f} |")

if __name__ == '__main__':
    main()
