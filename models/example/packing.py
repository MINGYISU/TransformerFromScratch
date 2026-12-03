"""Packing and batch arithmetic (lesson I19): fill every position with a real token, and split one big batch into
smaller micro-batches without changing the gradient.
"""
import random
import torch
from modules.loss import cross_entropy

def pack(tokenizer, words, block_size: int):
    """Glue all words (each followed by <EOS>) into ONE long stream of tokens and cut it into blocks.
    Returns inputs and targets [n_blocks, block_size], the target being the input shifted by one. No padding at all.
    """
    vocab, eos = tokenizer.vocabulary, tokenizer.vocabulary['<EOS>']
    stream = []
    for word in words:
        stream += [vocab.get(c, 0) for c in word] + [eos]
    n = (len(stream) - 1) // block_size
    ids = torch.tensor(stream[:n * block_size + 1])
    return ids[:-1].view(n, block_size), ids[1:].view(n, block_size)

def padding_fraction(words, batch_size: int, seed: int=0) -> float:
    """If every batch is padded to its longest word (+1 for <EOS>), how much of it is padding?"""
    rng = random.Random(seed)
    padded = real = 0
    for _ in range(1000):
        lengths = [len(rng.choice(words)) + 1 for _ in range(batch_size)]
        padded += max(lengths) * batch_size
        real += sum(lengths)
    return 1 - real / padded

def loss_sum(model, input_ids, target_ids, ignore_index: int=0):
    """The SUM of the per-token losses, and how many tokens counted. (Padding positions are skipped.)"""
    logits = model(input_ids)
    flat_targets = target_ids.reshape(-1)
    n_tokens = (flat_targets != ignore_index).sum()
    mean_loss = cross_entropy(logits.reshape(-1, logits.size(-1)), flat_targets, ignore_index=ignore_index)
    return mean_loss * n_tokens, n_tokens

def gradient_of(model, micro_batches, normalise: str='tokens'):
    """The gradient we get by processing the micro-batches one after the other and adding up (gradient accumulation).
    normalise='tokens': divide by the total number of tokens in all micro-batches  (equals one big batch)
    normalise='micro':  average each micro-batch's own mean loss                    (the common mistake)
    """
    model_params = list(model.parameters())
    for p in model_params:
        p.grad = None
    total_tokens = sum((t != 0).sum() for _, t in micro_batches)
    for input_ids, target_ids in micro_batches:
        total, n = loss_sum(model, input_ids, target_ids)
        loss = total / total_tokens if normalise == 'tokens' else (total / n) / len(micro_batches)
        loss.backward()                           # gradients ADD UP across micro-batches
    return torch.cat([p.grad.flatten() for p in model_params])
