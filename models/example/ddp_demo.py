"""REAL data parallelism on two processes of your CPU (lesson A05): python -m models.example.ddp_demo
Two processes each train on half of every batch and average their gradients with torch.distributed.all_reduce,
and we check that the result equals training on the whole batch in one process."""
import os
import sys
import random
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from models.example.model import MyGPT
from models.example.packing import loss_sum
from models.example.train import FRUITS

def run(rank, world_size, queue):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29511')
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo0' if sys.platform == 'darwin' else 'lo')     # talk over the loopback interface only: no hostname lookup, no network needed
    dist.init_process_group('gloo', rank=rank, world_size=world_size)        # 'gloo' = the CPU communication backend
    torch.manual_seed(0)                                                       # same seed: both processes start with the same model
    model = MyGPT(max_seq_length=50, embed_dim=16, num_layers=1, num_heads=2)
    random.seed(0)
    ids, _ = model.tokenizer.tokenize(random.choices(FRUITS, k=8))             # the same 8 words in every process
    x, y = ids[:, :-1], ids[:, 1:]
    total_tokens = (y != 0).sum()
    mine = slice(rank * 4, rank * 4 + 4)                                       # ...but each process only works on ITS half
    total, _ = loss_sum(model, x[mine], y[mine])
    (total / total_tokens).backward()
    flat = torch.cat([p.grad.flatten() for p in model.parameters()])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)                                # everyone receives the sum of everyone's gradient
    if rank == 0:
        for p in model.parameters():
            p.grad = None
        whole, _ = loss_sum(model, x, y)
        (whole / total_tokens).backward()
        reference = torch.cat([p.grad.flatten() for p in model.parameters()])
        queue.put((flat - reference).abs().max().item())
    dist.destroy_process_group()

def main():
    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    mp.spawn(run, args=(2, queue), nprocs=2, join=True)
    print('largest difference between 2-process data parallel and one process:', queue.get())

if __name__ == '__main__':
    main()
