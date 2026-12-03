"""Reinforcement learning from scratch: the small formulas behind REINFORCE, reward models, RLHF, DPO and GRPO.
See lessons I11-I15 and A01-A05. Every function is a few lines of plain tensor math.
"""
import torch
from .function import log_softmax, log_sigmoid

# ---------- rewards over time ----------

def discounted_returns(rewards: torch.Tensor, gamma: float=1.0) -> torch.Tensor:
    """The return at step t = reward now + gamma * (return at step t+1).  rewards [T] -> returns [T].
    gamma=1: every step gets the sum of all rewards still to come; gamma<1: far-away rewards count less.
    See lessons/3_advanced/01_text_generation_as_rl.md.
    """
    returns = torch.zeros_like(rewards, dtype=torch.float)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns

# ---------- policy gradient ----------

def token_log_probs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(token that was actually chosen) at every position.  logits [..., V], targets [...] -> [...]"""
    return log_softmax(logits).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

def reinforce_loss(log_probs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """REINFORCE: make actions that did better than expected more likely, worse ones less likely.
    log_probs [N]: log p(action) for each sampled action (with gradient)
    advantages [N]: reward - baseline (no gradient flows through it)
    It is cross-entropy on our own samples, weighted by the advantage. See lessons/2_intermediate/13_policy_gradient.md.
    """
    return -(advantages.detach() * log_probs).mean()

def group_advantages(rewards: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    """GRPO: compare each answer with the other answers to the SAME prompt.
    rewards [P, G] (P prompts, G answers each) -> (reward - group mean) / group std.
    See lessons/3_advanced/05_grpo_and_verifiable_rewards.md.
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)

def ppo_clip_loss(log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
                  clip: float=0.2) -> torch.Tensor:
    """PPO: like REINFORCE, but once the probability ratio new/old has moved past 1 ± clip in the direction the
    advantage wants, there is no more gain (and no more gradient), so one batch can't keep pushing the policy.
    See lessons/3_advanced/03_rlhf.md (Going deeper).
    """
    ratio = torch.exp(log_probs - old_log_probs.detach())
    advantages = advantages.detach()
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantages
    return -torch.minimum(unclipped, clipped).mean()

# ---------- staying close to the reference model ----------

def kl_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) = sum_i p_i (log p_i - log q_i), along the last dimension.  [..., V] -> [...]
    0 when the two distributions are equal, larger the more p moves away from q.
    """
    log_p, log_q = log_softmax(logits_p), log_softmax(logits_q)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)

# ---------- learning from preferences ----------

def bradley_terry_loss(reward_chosen: torch.Tensor, reward_rejected: torch.Tensor) -> torch.Tensor:
    """Reward model loss: -log σ(r_chosen - r_rejected), averaged over the pairs.
    Pushes the preferred answer's score above the other one's. See lessons/3_advanced/02_reward_models.md.
    """
    return -log_sigmoid(reward_chosen - reward_rejected).mean()

def dpo_loss(log_prob_chosen: torch.Tensor, log_prob_rejected: torch.Tensor,
             ref_log_prob_chosen: torch.Tensor, ref_log_prob_rejected: torch.Tensor,
             beta: float=0.1) -> torch.Tensor:
    """Direct Preference Optimization: Bradley-Terry where the "reward" of an answer is
    beta * (log π(answer) - log π_ref(answer)). Inputs [N] are sequence log-probabilities.
    See lessons/3_advanced/04_dpo.md.
    """
    reward_chosen = beta * (log_prob_chosen - ref_log_prob_chosen.detach())
    reward_rejected = beta * (log_prob_rejected - ref_log_prob_rejected.detach())
    return bradley_terry_loss(reward_chosen, reward_rejected)
