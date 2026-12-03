"""DPO: learn Captain Arr's taste straight from his choices — no reward model, no sampling during training.
See lessons/3_advanced/12_dpo.md.
"""
import random
import torch
from modules.optim import AdamW
from modules.rl import dpo_loss
from models.rl.common import frozen_copy, sequence_log_probs

def train_dpo(model, pairs: list, steps: int=200, batch_size: int=32, lr: float=1e-3, beta: float=0.1,
              seed: int=0, log_every: int=10):
    """Train `model` in place on (prompt, chosen, rejected) pairs. Returns the history of the loss
    and of the "implicit reward margin" beta * (how much more the chosen answer gained than the rejected one).
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    ref = frozen_copy(model)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    tok = model.tokenizer
    history = []
    for step in range(steps):
        batch = rng.sample(pairs, k=min(batch_size, len(pairs)))
        prompt_len = len(batch[0][0])
        chosen, _ = tok.tokenize([c for _, c, _ in batch])        # whole words, ending with <EOS>
        rejected, _ = tok.tokenize([r for _, _, r in batch])
        logp_c, logp_r = sequence_log_probs(model, chosen, prompt_len), sequence_log_probs(model, rejected, prompt_len)
        with torch.no_grad():
            ref_c, ref_r = sequence_log_probs(ref, chosen, prompt_len), sequence_log_probs(ref, rejected, prompt_len)
        loss = dpo_loss(logp_c, logp_r, ref_c, ref_r, beta=beta)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == steps - 1:
            margin = beta * ((logp_c - ref_c) - (logp_r - ref_r)).mean().item()
            history.append({'step': step, 'loss': loss.item(), 'margin': margin})
    return history
