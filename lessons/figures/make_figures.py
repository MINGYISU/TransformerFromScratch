"""Regenerate the figures used in the lessons:  pip install matplotlib && python lessons/figures/make_figures.py"""
import math
import pathlib
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).parent
sys.path.insert(0, str(OUT.parent.parent))   # repo root, so we can import our own modules
import torch
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)

def xs(lo, hi, n=200):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

# 00: an LLM outputs a probability for every possible next token
fig, ax = plt.subplots(figsize=(6, 3))
tokens, probs = ['a', 'e', 'o', 'i', '<EOS>', 'z'], [0.86, 0.05, 0.04, 0.03, 0.01, 0.01]
ax.bar(tokens, probs, color=['tab:green'] + ['tab:gray'] * 5)
ax.set_title('Input "ban" → probability of each next token')
ax.set_ylabel('probability')
save(fig, '00_next_token.png')

# 01: scalar, vector, matrix, 3-D tensor
fig, axes = plt.subplots(1, 4, figsize=(10, 3.2))
def grid(ax, rows, cols, title, depth=1):
    for d in range(depth - 1, -1, -1):
        for r in range(rows):
            for c in range(cols):
                ax.add_patch(plt.Rectangle((c + 0.3 * d, rows - 1 - r + 0.3 * d), 1, 1,
                                           facecolor='tab:blue' if d == 0 else 'lightsteelblue', edgecolor='white', lw=2))
    ax.set_xlim(-0.5, 4.8); ax.set_ylim(-0.3, 3.8); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title)
grid(axes[0], 1, 1, 'scalar\nshape []')
grid(axes[1], 1, 4, 'vector\nshape [4]')
grid(axes[2], 3, 4, 'matrix\nshape [3, 4]')
grid(axes[3], 3, 4, '3-D tensor\nshape [2, 3, 4]', depth=2)
save(fig, '01_tensors.png')

# 02: f(x) = x² and its slope (tangent lines)
fig, ax = plt.subplots(figsize=(6, 4))
x = xs(-3, 3)
ax.plot(x, [v * v for v in x], color='black', label='f(x) = x²')
for x0, color in [(-2, 'tab:red'), (0, 'tab:gray'), (1, 'tab:blue')]:
    slope = 2 * x0
    t = xs(x0 - 1, x0 + 1, 2)
    ax.plot(t, [x0 * x0 + slope * (v - x0) for v in t], color=color, lw=2, label=f'slope at x={x0}: {slope}')
    ax.plot([x0], [x0 * x0], 'o', color=color)
ax.set_xlabel('x'); ax.set_ylabel('f(x)'); ax.legend()
save(fig, '02_slope.png')

# 03: loss as a function of a guess
fig, ax = plt.subplots(figsize=(6, 4))
answer = 3.0
g = xs(-1, 7)
ax.plot(g, [(v - answer) ** 2 for v in g], color='black')
ax.plot([answer], [0], 'o', color='tab:green', ms=10, label='best guess = 3, loss = 0')
ax.plot([6], [9], 'o', color='tab:red', ms=10, label='guess = 6, loss = 9')
ax.set_xlabel('our guess'); ax.set_ylabel('loss = (guess − 3)²'); ax.legend()
save(fig, '03_loss.png')

# 04: gradient descent on f(x) = x² with three learning rates
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, lr, steps, title in zip(axes, [0.05, 0.3, 1.1], [8, 8, 4],
                                ['too small (lr = 0.05): slow', 'good (lr = 0.3)', 'too big (lr = 1.1): blows up']):
    x = xs(-5.5, 5.5)
    ax.plot(x, [v * v for v in x], color='lightgray')
    path = [3.0]
    for _ in range(steps):
        path.append(path[-1] - lr * 2 * path[-1])
    ax.plot(path, [p * p for p in path], 'o-', color='tab:blue', ms=5)
    ax.plot([path[0]], [path[0] ** 2], 'o', color='tab:red', ms=8)
    ax.set_title(title); ax.set_xlabel('x'); ax.set_ylim(-0.5, 31)
axes[0].set_ylabel('f(x) = x²')
save(fig, '04_gradient_descent.png')

# 06: activation functions
fig, ax = plt.subplots(figsize=(6, 4))
x = xs(-3, 3)
ax.plot(x, [max(0.0, v) for v in x], label='ReLU', lw=2)
ax.plot(x, [v * 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x], label='GELU', lw=2, ls='--')
ax.axhline(0, color='lightgray', lw=1); ax.set_xlabel('input'); ax.set_ylabel('output'); ax.legend()
save(fig, '06_activations.png')
# 07: XOR — no single line separates the classes; a small network bends the boundary
from models.mlp.xor import train as train_xor, X as XOR_X, Y as XOR_Y
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax in axes:
    for (x1, x2), y in zip(XOR_X.tolist(), XOR_Y.squeeze().tolist()):
        ax.scatter(x1, x2, s=250, c='tab:orange' if y else 'tab:blue', edgecolors='black', zorder=3)
        ax.annotate(f'XOR = {int(y)}', (x1, x2), textcoords='offset points', xytext=(0, 14), ha='center')
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.6); ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_aspect('equal')
axes[0].plot([-0.5, 1.5], [1.2, -0.3], '--', color='gray'); axes[0].set_title('a straight line always gets one wrong')
xor_net = train_xor(verbose=False)
g = torch.linspace(-0.5, 1.6, 120)
gx, gy = torch.meshgrid(g, g, indexing='xy')
with torch.no_grad():
    z = xor_net(torch.stack([gx.flatten(), gy.flatten()], dim=-1)).reshape(gx.shape)
axes[1].contourf(gx, gy, z > 0.5, levels=[-0.5, 0.5, 1.5], colors=['#cfe0f3', '#fde0c5'])
axes[1].set_title('a tiny network learns a bent boundary')
save(fig, '07_xor.png')

# 09: cross-entropy = -log(p of the correct answer)
fig, ax = plt.subplots(figsize=(6, 4))
p = xs(0.01, 1.0)
ax.plot(p, [-math.log(v) for v in p], color='black')
for pv, color in [(0.9, 'tab:green'), (0.5, 'tab:orange'), (0.05, 'tab:red')]:
    ax.plot([pv], [-math.log(pv)], 'o', ms=9, color=color, label=f'p = {pv} → loss = {-math.log(pv):.2f}')
ax.set_xlabel('probability the model gave to the correct answer'); ax.set_ylabel('loss = −log p'); ax.legend()
save(fig, '09_cross_entropy.png')

# 11: paths of SGD, momentum and Adam on a long, narrow valley f(x, y) = 0.05 x² + y²
from modules.optim import SGD, Adam
def valley(w): return 0.05 * w[0] ** 2 + w[1] ** 2
fig, ax = plt.subplots(figsize=(8, 4))
gx, gy = torch.meshgrid(torch.linspace(-5.5, 1, 100), torch.linspace(-2.2, 2.2, 100), indexing='xy')
ax.contour(gx, gy, 0.05 * gx ** 2 + gy ** 2, levels=15, colors='lightgray')
for name, make, color in [('SGD', lambda p: SGD(p, lr=0.9), 'tab:red'),
                          ('SGD + momentum', lambda p: SGD(p, lr=0.3, momentum=0.7), 'tab:blue'),
                          ('Adam', lambda p: Adam(p, lr=0.2), 'tab:green')]:
    w = torch.tensor([-5.0, 2.0], requires_grad=True)
    opt, path = make([w]), [w.detach().clone()]
    for _ in range(25):
        opt.zero_grad(); valley(w).backward(); opt.step(); path.append(w.detach().clone())
    path = torch.stack(path)
    ax.plot(path[:, 0], path[:, 1], 'o-', ms=3, color=color, label=name)
ax.plot([0], [0], '*', ms=15, color='black', label='minimum')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_title('25 steps on a long, narrow valley'); ax.legend(loc='lower right')
save(fig, '11_optimizers.png')

# 12: warmup + cosine learning-rate schedule
from modules.optim import warmup_cosine_lr
fig, ax = plt.subplots(figsize=(6, 3.5))
steps = list(range(2000))
ax.plot(steps, [warmup_cosine_lr(s, 3e-3, 100, 2000, 3e-4) for s in steps], color='tab:blue')
ax.axvspan(0, 100, color='tab:orange', alpha=0.2, label='warmup')
ax.set_xlabel('training step'); ax.set_ylabel('learning rate'); ax.legend()
save(fig, '12_lr_schedule.png')
# 27: MyGPT, bottom to top, with the code that implements each box
from matplotlib.patches import FancyBboxPatch, Rectangle
fig, ax = plt.subplots(figsize=(12.5, 13.5))
ax.set_xlim(0, 13); ax.set_ylim(0, 14); ax.axis('off')
CX, W = 4.4, 4.2

def box(cy, text, color, cx=CX, w=W, h=0.75):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0.05,rounding_size=0.15',
                                facecolor=color, edgecolor='black', lw=1.2, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=11, zorder=3)

def arrow(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=1.4, shrinkA=0, shrinkB=0), zorder=1)

def plus(cy, cx=CX):
    ax.add_patch(plt.Circle((cx, cy), 0.22, facecolor='white', edgecolor='black', lw=1.2, zorder=3))
    ax.text(cx, cy, '+', ha='center', va='center', fontsize=14, zorder=4)

def note(cy, text):
    ax.text(7.4, cy, text, ha='left', va='center', fontsize=10, family='monospace', color='#333333')

def residual(y_from, y_to):
    x = CX - W / 2 - 0.4
    ax.plot([CX, x, x], [y_from, y_from, y_to], color='black', lw=1.2, zorder=1)
    arrow(x, y_to, CX - 0.22, y_to)

box(0.6, 'input ids   [B, T]', '#eeeeee')
note(0.6, 'tokenizer.tokenize(texts)            · 13')
arrow(CX - 1.1, 0.98, CX - 1.1, 1.5); arrow(CX + 1.1, 0.98, CX + 1.1, 1.5)
box(1.9, 'token\nembedding', '#f6c7c7', cx=CX - 1.1, w=2.0)
box(1.9, 'positional embedding\nof positions 0…T−1', '#f6c7c7', cx=CX + 1.1, w=2.0)
note(1.9, 'MyGPT.encode:\ntoken_embed[ids] + pos_embed[:T]     · 14, 15')
plus(2.9); arrow(CX - 1.1, 2.3, CX - 0.18, 2.77); arrow(CX + 1.1, 2.3, CX + 0.18, 2.77)
arrow(CX, 3.12, CX, 3.92)

ax.add_patch(Rectangle((CX - W / 2 - 0.8, 3.55), W + 1.6, 6.35, facecolor='#f4f4f4', edgecolor='gray', lw=1.2, ls='--', zorder=0))
ax.text(CX - W / 2 - 0.95, 6.7, 'TransformerBlock\n× num_layers\n(self.blocks)', ha='right', va='center', fontsize=11, fontweight='bold')
box(4.3, 'LayerNorm  (ln1)', '#fbeeb8')
note(4.3, 'LayerNorm → layer_norm()             · 19')
arrow(CX, 4.68, CX, 5.05)
box(5.5, 'masked multi-head\nself-attention  (attn)', '#fbd5a5', h=0.9)
note(5.5, 'MultiHeadSelfAttention → mha()\n  → attention() with causal mask     · 16–18')
arrow(CX, 5.95, CX, 6.48); plus(6.7); residual(3.92, 6.7)
note(6.7, 'x = x + attn_out    (residual)        · 20')
arrow(CX, 6.92, CX, 7.32)
box(7.7, 'LayerNorm  (ln2)', '#fbeeb8')
arrow(CX, 8.08, CX, 8.3)
box(8.75, 'feed-forward  (mlp)\nLinear → GELU → Linear', '#c9dcf2', h=0.9)
note(8.75, 'FeedForward: fc1 → gelu() → fc2      · 05, 06, 20')
arrow(CX, 9.2, CX, 9.38); plus(9.6); residual(7.12, 9.6)
note(9.6, 'x = x + mlp_out     (residual)        · 20')
arrow(CX, 9.82, CX, 10.42)

box(10.8, 'final LayerNorm  (ln_f)', '#fbeeb8')
note(10.8, 'self.ln_f(x)                         · 19, 22')
arrow(CX, 11.18, CX, 11.55)
box(12.0, 'linear to vocabulary:  x @ token_embedᵀ\n→ logits   [B, T, V]', '#d7ecd0', h=0.9)
note(12.0, 'MyGPT.forward (weight tying)         · 22')
arrow(CX, 12.45, CX, 12.83)
box(13.2, 'softmax → next-token probabilities', '#d7ecd0')
note(13.2, 'softmax() in MyGPT.generate          · 08, 24')
save(fig, '27_mygpt.png')
# 26: training experiments (results from: python -m models.example.experiments)
import json
results = json.loads((OUT.parent.parent / 'models/example/experiment_results.json').read_text())
floor = results['best_possible']['loss']
fig, axes = plt.subplots(2, 4, figsize=(20, 8.5), sharey=True)
axes.flat[-1].axis('off')
for ax, (name, runs) in zip(axes.flat, results['experiments'].items()):
    for r in runs:
        short = r['label'].replace('batch_size=32, embed_dim=64, num_layers=1, max_lr=0.01', 'winners combined')
        ax.plot(r['curve_steps'], r['curve_loss'], lw=2, label=short)
    ax.axhline(floor, color='black', ls='--', lw=1, label=f'best possible ({floor:.3f})')
    ax.set_yscale('log'); ax.set_title(name); ax.set_xlabel('training step'); ax.legend(fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel('loss on all fruits (log scale)')
fig.suptitle(f"Loss during training, mean of {len(results['seeds'])} seeds — change one setting at a time", fontsize=14)
save(fig, '26_experiments.png')
# 29-36: reinforcement learning (results from: python -m models.rl.experiments)
rl = json.loads((OUT.parent.parent / 'models/rl/rl_results.json').read_text())

# 29: bandits — average reward so far, mean of 20 runs
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, curve in rl['bandits']['curves'].items():
    ax.plot(range(1, len(curve) + 1), curve, lw=2, label=f"{name}: {rl['bandits']['average_reward'][name]:.2f}")
ax.axhline(0.7, color='black', ls='--', lw=1, label='always the best machine: 0.70')
ax.axhline(0.5, color='gray', ls=':', lw=1, label='random: 0.50')
ax.set_xlabel('pull'); ax.set_ylabel('average reward so far'); ax.set_ylim(0, 0.8); ax.legend(fontsize=9, loc='lower right')
ax.set_title('Three slot machines (pay 0.3 / 0.5 / 0.7), mean of 20 runs')
save(fig, '29_bandits.png')

# 30: REINFORCE with and without a baseline, every run drawn
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, r) in zip(axes, rl['baseline_effect'].items()):
    for run in r['p_best_runs']:
        ax.plot(run, color='tab:blue' if name == 'with baseline' else 'tab:red', alpha=0.35, lw=1)
    ax.set_title(f"{name}: {r['failed_runs']} of 20 runs fail")
    ax.set_xlabel('pull'); ax.axhline(1 / 3, color='gray', ls=':', lw=1)
axes[0].set_ylabel('probability of playing the best machine')
fig.suptitle('REINFORCE when every reward is positive (1 or 2 coins), 20 runs each')
save(fig, '30_baseline.png')

# 34/35: what each method does to the fruit model
methods = [('before', rl['rlhf']['base'])] + [(f'RLHF\nβ={b}', rl['rlhf'][b]) for b in ('0.0', '0.05', '0.2', '1.0')]
methods += [('best of 16\n(no training)', rl['reward_model']['best_of_n']['16']), ('DPO\nβ=0.5', rl['dpo']['0.0001'])]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
names = [m[0] for m in methods]
colors = ['tab:gray'] + ['tab:red', 'tab:orange', 'tab:olive', 'tab:green'] + ['tab:purple', 'tab:blue']
axes[0].bar(names, [m[1]['r_per_word'] for m in methods], color=colors)
axes[0].set_title("Captain Arr's score: r's per word (higher = he's happier)")
axes[1].bar(names, [100 * m[1]['real_fruit'] for m in methods], color=colors)
axes[1].set_title('real fruit names (%)'); axes[1].set_ylim(0, 105)
for ax in axes:
    ax.tick_params(axis='x', labelsize=9)
save(fig, '34_rlhf.png')

# 36: REINFORCE vs GRPO on a checkable reward (is it a real fruit?)
fig, ax = plt.subplots(figsize=(7, 4))
for name in ('REINFORCE (batch baseline)', 'GRPO (group of 8)', 'GRPO + KL (β = 0.05)'):
    ax.plot(rl['grpo']['steps'], rl['grpo'][name]['curve'], lw=2, marker='o', ms=3, label=name)
ax.set_xlabel('RL step'); ax.set_ylabel('reward = fraction of real fruit names'); ax.set_ylim(0, 1)
ax.set_title('Learning from a checkable reward, mean of 3 seeds'); ax.legend()
save(fig, '36_grpo.png')
print('figures written to', OUT)
