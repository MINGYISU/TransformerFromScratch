"""A reward model: a copy of MyGPT whose output is ONE number per text instead of next-token scores.
Trained on Captain Arr's choices with the Bradley-Terry loss. See lessons/3_advanced/10_reward_models.md.
"""
import copy
import random
import torch
from modules.module import Module, Parameter
from modules.optim import AdamW
from modules.rl import bradley_terry_loss
from models.example.model import MyGPT
from models.rl.common import sample
from models.rl.preferences import captain_arr

class RewardModel(Module):
    def __init__(self, gpt: MyGPT):
        super().__init__()
        self.gpt = copy.deepcopy(gpt)                     # start from what the language model already knows
        self.tokenizer = gpt.tokenizer
        self.head = Parameter(torch.zeros(gpt.embed_dim))  # hidden vector -> one score

    def _param_keys(self):
        return 'gpt', 'head'

    def _config_keys(self):
        return self._param_keys()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [B, T] (each text ends with <EOS>, then padding 0) -> rewards [B]"""
        x = self.gpt.ln_f(self.gpt.blocks(self.gpt.encode(ids)))   # [B, T, E]
        last = (ids != 0).sum(dim=1) - 1                           # position of <EOS>: it has read the whole text
        return x[torch.arange(len(ids)), last] @ self.head          # [B]

    def score(self, words: list) -> torch.Tensor:
        ids, _ = self.tokenizer.tokenize(words)
        return self(ids)

def train_reward_model(gpt: MyGPT, pairs: list, steps: int=200, batch_size: int=32, lr: float=1e-3, seed: int=0):
    """pairs: list of (prompt, chosen, rejected) words. Returns the trained RewardModel."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    rm = RewardModel(gpt)
    opt = AdamW(rm.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        batch = rng.sample(pairs, k=min(batch_size, len(pairs)))
        loss = bradley_terry_loss(rm.score([c for _, c, _ in batch]), rm.score([r for _, _, r in batch]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return rm

def pair_accuracy(rm: RewardModel, pairs: list) -> float:
    """How often the reward model ranks the captain's choice higher (pairs he chose by coin flip are skipped)."""
    pairs = [p for p in pairs if captain_arr(p[1]) != captain_arr(p[2])]
    with torch.no_grad():
        chosen, rejected = rm.score([c for _, c, _ in pairs]), rm.score([r for _, _, r in pairs])
    return (chosen > rejected).float().mean().item()

def best_of_n(model, rm: RewardModel, prompts: list, n: int=4) -> list:
    """The cheapest way to use a reward model: write n answers per prompt, keep the one it likes best."""
    _, words = sample(model, [p for p in prompts for _ in range(n)])
    with torch.no_grad():
        rewards = rm.score(words).view(len(prompts), n)
    return [words[i * n + j] for i, j in enumerate(rewards.argmax(dim=1).tolist())]
