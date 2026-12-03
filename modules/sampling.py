"""Choosing the next token: temperature, top-k and top-p, written by hand.
All functions take logits of shape [..., V] and return something of the same shape.
See lessons/1_basic/19_temperature.md and lessons/2_intermediate/11_sampling_strategies.md.
"""
import torch
from .function import softmax

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide the logits by t. t < 1 sharpens the distribution, t > 1 flattens it."""
    return logits / temperature

def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest logits; the rest become -inf (probability 0)."""
    kth_best = logits.topk(min(k, logits.shape[-1]), dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth_best, -float('inf'))

def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest group of top tokens whose probabilities add up to at least p."""
    probs = softmax(logits)
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    # a token is dropped if the tokens BEFORE it already reached p (so the best token always stays)
    drop_sorted = sorted_probs.cumsum(dim=-1) - sorted_probs >= p
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
    return logits.masked_fill(drop, -float('inf'))

def next_token_probs(logits: torch.Tensor, temperature: float=1.0, top_k: int=None, top_p: float=None) -> torch.Tensor:
    """Logits -> the probabilities we actually sample from. Order: temperature, then top-k, then top-p."""
    logits = apply_temperature(logits, temperature)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return softmax(logits)
