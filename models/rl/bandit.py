"""Slot machines ("multi-armed bandits"): the smallest reinforcement-learning problem (lessons I11-I13).

Each machine pays 1 coin with its own hidden probability. Which one should you play?
"""
import math
import random
import torch
from modules.function import softmax, log_softmax
from modules.optim import SGD
from modules.rl import reinforce_loss

class Bandit:
    def __init__(self, payout_probs=(0.3, 0.5, 0.7), bonus: float=0.0, seed: int=0):
        self.payout_probs = list(payout_probs)        # hidden from the player!
        self.bonus = bonus                            # coins paid on every pull, win or lose
        self.rng = random.Random(seed)

    def n_actions(self) -> int:
        return len(self.payout_probs)

    def pull(self, action: int) -> float:
        return self.bonus + (1.0 if self.rng.random() < self.payout_probs[action] else 0.0)

def epsilon_greedy(bandit: Bandit, steps: int=500, epsilon: float=0.1, seed: int=0) -> dict:
    """Keep an average reward per machine. Usually play the best-looking one (exploit),
    but with probability epsilon play a random one (explore)."""
    rng = random.Random(seed)
    counts, values = [0] * bandit.n_actions(), [0.0] * bandit.n_actions()
    rewards = []
    for _ in range(steps):
        if rng.random() < epsilon:
            action = rng.randrange(bandit.n_actions())                          # explore
        else:
            action = max(range(bandit.n_actions()), key=lambda a: values[a])    # exploit
        reward = bandit.pull(action)
        counts[action] += 1
        values[action] += (reward - values[action]) / counts[action]            # running average
        rewards.append(reward)
    return {'values': values, 'counts': counts, 'rewards': rewards}

def ucb(bandit: Bandit, steps: int=500, c: float=2.0) -> dict:
    """Upper Confidence Bound: play the machine whose value could still be the highest:
    average + c * sqrt(log t / plays). Rarely played machines get a big bonus."""
    n = bandit.n_actions()
    counts, values, rewards = [0] * n, [0.0] * n, []
    for t in range(1, steps + 1):
        if t <= n:
            action = t - 1                                                       # try each machine once
        else:
            action = max(range(n), key=lambda a: values[a] + c * math.sqrt(math.log(t) / counts[a]))
        reward = bandit.pull(action)
        counts[action] += 1
        values[action] += (reward - values[action]) / counts[action]
        rewards.append(reward)
    return {'values': values, 'counts': counts, 'rewards': rewards}

def thompson(bandit: Bandit, steps: int=500, seed: int=0) -> dict:
    """Thompson sampling: keep a belief (a Beta distribution) about each machine's payout probability,
    draw one guess from each belief, and play the machine with the best guess."""
    rng = random.Random(seed)
    n = bandit.n_actions()
    wins, losses, rewards = [1] * n, [1] * n, []
    for _ in range(steps):
        action = max(range(n), key=lambda a: rng.betavariate(wins[a], losses[a]))
        reward = bandit.pull(action)
        wins[action] += reward
        losses[action] += 1 - reward
        rewards.append(reward)
    return {'values': [w / (w + l) for w, l in zip(wins, losses)],
            'counts': [w + l - 2 for w, l in zip(wins, losses)], 'rewards': rewards}

def reinforce_bandit(bandit: Bandit, steps: int=500, lr: float=0.1, baseline: bool=True, seed: int=0) -> dict:
    """A policy = softmax over one learnable score per machine. Play, then push up log p(action)
    in proportion to (reward - baseline). The baseline is the average reward so far."""
    torch.manual_seed(seed)
    scores = torch.zeros(bandit.n_actions(), requires_grad=True)
    opt = SGD([scores], lr=lr)
    average, probs_history, rewards = 0.0, [], []
    for t in range(1, steps + 1):
        probs = softmax(scores.detach())
        action = torch.multinomial(probs, num_samples=1).item()                 # act
        reward = bandit.pull(action)                                             # get scored
        advantage = reward - (average if baseline else 0.0)
        loss = reinforce_loss(log_softmax(scores)[action], torch.tensor(advantage))   # learn
        opt.zero_grad()
        loss.backward()
        opt.step()
        average += (reward - average) / t
        probs_history.append(softmax(scores.detach()).tolist())
        rewards.append(reward)
    return {'probs': probs_history, 'rewards': rewards}
