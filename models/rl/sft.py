"""Instruction tuning (SFT): teach the fruit model to answer a request, e.g. "red:" -> "cherry".
The trick: train on (instruction, answer) pairs and only grade the answer. See lessons/2_intermediate/14_instruction_tuning.md.
"""
import random
import torch
from modules.loss import cross_entropy
from modules.optim import AdamW
from models.rl.common import sample

COLORS = {
    'red': ['apple', 'cherry', 'berry', 'lychee'],
    'yellow': ['banana', 'lemon'],
    'green': ['lime', 'kiwi', 'pear', 'guava', 'melon'],
    'orange': ['orange', 'peach', 'papaya', 'mango'],
    'purple': ['grape', 'plum', 'fig'],
    'brown': ['coconut', 'date'],
}

def instruction(color: str) -> str:
    return f'{color}:'

def get_sft_batch(tokenizer, batch_size: int=16, rng: random.Random=random):
    """Like next-token training (lesson B17), but the instruction's positions get target 0 (= ignored),
    so the model is only graded on the answer.

        text:    r e d : c h e r r y <EOS>
        target:  - - - c h e r r y <EOS>        (- = ignored)
    """
    colors = [rng.choice(list(COLORS)) for _ in range(batch_size)]
    texts = [instruction(c) + rng.choice(COLORS[c]) for c in colors]
    ids, _ = tokenizer.tokenize(texts)
    input_ids, target_ids = ids[:, :-1], ids[:, 1:].clone()
    for row, color in enumerate(colors):
        target_ids[row, :len(instruction(color)) - 1] = 0
    return input_ids, target_ids

def follows_instructions(model, samples_per_color: int=20, seed: int=0) -> float:
    """Fraction of answers that are a fruit of the requested color."""
    torch.manual_seed(seed)
    correct = 0
    for color, fruits in COLORS.items():
        prompt = instruction(color)
        _, texts = sample(model, [prompt] * samples_per_color)
        correct += sum(text[len(prompt):] in fruits for text in texts)
    return correct / (samples_per_color * len(COLORS))

def sft(model, steps: int=300, batch_size: int=16, lr: float=1e-3, seed: int=0, eval_every: int=50):
    """Fine-tune `model` in place. Returns the history of loss and instruction-following."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for step in range(steps):
        input_ids, target_ids = get_sft_batch(model.tokenizer, batch_size, rng)
        logits = model(input_ids)
        loss = cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps - 1:
            history.append({'step': step, 'loss': loss.item(), 'follows': follows_instructions(model)})
    return history
