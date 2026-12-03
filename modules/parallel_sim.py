"""Distributed training, simulated on ONE machine so every step can be seen and checked (lesson A05).
'Workers' are just entries in a list; "communication" is plain tensor arithmetic.
"""
import torch
from models.example.packing import loss_sum

def worker_gradient(model, input_ids, target_ids, total_tokens):
    """What ONE worker computes: the gradient of its own share of the loss, divided by the tokens of the WHOLE batch."""
    for p in model.parameters():
        p.grad = None
    total, _ = loss_sum(model, input_ids, target_ids)
    (total / total_tokens).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

def data_parallel_gradients(model, input_ids, target_ids, n_workers):
    """Data parallelism: every worker has the same model and its own slice of the batch. Returns the list of per-worker gradients."""
    total_tokens = (target_ids != 0).sum()
    shards = zip(input_ids.chunk(n_workers), target_ids.chunk(n_workers))
    return [worker_gradient(model, x, y, total_tokens) for x, y in shards]

def ring_all_reduce(tensors):
    """Every worker ends with the SUM of all workers' tensors, using only neighbour-to-neighbour messages around a ring.
    Phase 1 (reduce-scatter): chunks travel around the ring and are added up, so each worker owns the finished sum of ONE chunk.
    Phase 2 (all-gather): the finished chunks travel around once more, so everybody has all of them.
    Returns the result for every worker and the numbers each worker sent (per worker: 2 * (N - 1) / N * size)."""
    n = len(tensors)
    chunks = [list(t.chunk(n)) for t in tensors]          # chunks[worker][i]
    sent = 0
    for step in range(n - 1):                              # reduce-scatter
        for worker in range(n):
            i = (worker - step) % n                        # the chunk this worker passes to its right neighbour
            chunks[(worker + 1) % n][i] = chunks[(worker + 1) % n][i] + chunks[worker][i]
        sent += len(chunks[0][0])
    for step in range(n - 1):                              # all-gather
        for worker in range(n):
            i = (worker + 1 - step) % n
            chunks[(worker + 1) % n][i] = chunks[worker][i].clone()
        sent += len(chunks[0][0])
    return [torch.cat(c) for c in chunks], sent

def memory_per_gpu_gb(n_params: float, n_gpus: int, stage: int) -> float:
    """Training state per GPU in GB, mixed precision (16 bytes per parameter: 2 weights + 2 gradients + 12 optimizer state).
    stage 0: plain data parallelism (DDP)     everything replicated
    stage 1: ZeRO-1   the optimizer state (12) is split among the GPUs
    stage 2: ZeRO-2   ... and the gradients (2) too
    stage 3: ZeRO-3 / FSDP   ... and the weights (2) too: nothing is replicated"""
    weights, grads, optimizer = 2.0, 2.0, 12.0
    per_param = {0: weights + grads + optimizer,
                 1: weights + grads + optimizer / n_gpus,
                 2: weights + (grads + optimizer) / n_gpus,
                 3: (weights + grads + optimizer) / n_gpus}[stage]
    return n_params * per_param / 1e9

def shard(tensor: torch.Tensor, n: int):
    """Cut a tensor into n equal pieces (what ZeRO-3 / FSDP keeps on each GPU)."""
    return list(tensor.flatten().chunk(n))

def all_gather(pieces, shape):
    """Put the pieces back together (what FSDP does just before a layer runs)."""
    return torch.cat(pieces).view(shape)
