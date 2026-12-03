"""Policy-gradient training for MyGPT (lessons A09, A11, A13): write words, score them, make good words more likely.

One loop covers three lessons:
    REINFORCE (31):  advantage = reward - mean reward of the batch
    RLHF      (34):  + beta * KL(policy || reference), so the model can't drift far from what it was
    GRPO      (36):  group_size answers per prompt; advantage = reward compared with the same prompt's group
"""
import random
import torch
from modules.optim import AdamW
from modules.rl import reinforce_loss, group_advantages, kl_divergence
from models.rl.common import FIRST_LETTERS, sample, completion_log_probs, frozen_copy

def rl_train(model, reward_fn, steps: int=150, batch_size: int=64, lr: float=1e-3, beta: float=0.0,
             group_size: int=None, prompts: list=FIRST_LETTERS, seed: int=0, log_every: int=10, verbose: bool=False,
             max_new_tokens: int=12):
    """Train `model` in place.
    reward_fn: list of words -> tensor of rewards [B]
    Returns the history: a list of {'step', 'reward', 'kl', 'words'} every log_every steps.
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    ref = frozen_copy(model)                                   # the model before RL, for the KL leash
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for step in range(steps):
        if group_size:   # GRPO: a few prompts, each answered group_size times
            batch_prompts = [p for p in rng.sample(prompts, k=batch_size // group_size) for _ in range(group_size)]
        else:
            batch_prompts = [rng.choice(prompts) for _ in range(batch_size)]
        prompt_len = len(batch_prompts[0])

        ids, words = sample(model, batch_prompts, max_new_tokens)              # 1. act
        rewards = torch.as_tensor(reward_fn(words), dtype=torch.float).detach()   # 2. get scored
        if group_size:
            advantages = group_advantages(rewards.view(-1, group_size)).view(-1)
        else:
            advantages = rewards - rewards.mean()              # better or worse than usual?

        token_lp, logits, mask = completion_log_probs(model, ids, prompt_len)
        loss = reinforce_loss(token_lp.sum(dim=-1), advantages)  # 3. learn
        with torch.no_grad():
            ref_logits = ref(ids[:, :-1])[:, prompt_len - 1:]
        kl = (kl_divergence(logits, ref_logits) * mask).sum(dim=-1).mean()   # per word, summed over its tokens
        if beta:
            loss = loss + beta * kl

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == steps - 1:
            history.append({'step': step, 'reward': rewards.mean().item(), 'kl': kl.item(), 'words': words[:8]})
            if verbose:
                print(f"step {step:3d} | reward {rewards.mean().item():6.3f} | kl {kl.item():6.3f} | {' '.join(words[:6])}")
    return history
