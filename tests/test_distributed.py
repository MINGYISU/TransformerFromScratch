"""Simulated and real data parallelism (lesson A05)."""
import random
import torch
from models.example.model import MyGPT
from models.example.train import FRUITS
from models.example.packing import gradient_of
from modules.parallel_sim import data_parallel_gradients, ring_all_reduce, memory_per_gpu_gb, shard, all_gather

def test_summing_worker_gradients_equals_the_big_batch_gradient():
    torch.manual_seed(0); random.seed(0)
    model = MyGPT(max_seq_length=50, embed_dim=16, num_layers=1, num_heads=2)
    ids, _ = model.tokenizer.tokenize(random.choices(FRUITS, k=8))
    x, y = ids[:, :-1], ids[:, 1:]
    per_worker = data_parallel_gradients(model, x, y, n_workers=4)
    assert len(per_worker) == 4
    assert torch.allclose(sum(per_worker), gradient_of(model, [(x, y)]), atol=1e-6)

def test_ring_all_reduce_gives_everyone_the_sum_and_sends_2_n_minus_1_over_n():
    tensors = [torch.randn(12) for _ in range(4)]
    results, sent = ring_all_reduce(tensors)
    for result in results:
        assert torch.allclose(result, sum(tensors), atol=1e-6)
    assert sent == 2 * (4 - 1) * 12 // 4

def test_zero_memory_table_for_a_7b_model_on_8_gpus():
    assert [round(memory_per_gpu_gb(7e9, 8, s), 1) for s in range(4)] == [112.0, 38.5, 26.2, 14.0]

def test_shard_and_gather_roundtrip():
    w = torch.randn(6, 4)
    assert torch.equal(all_gather(shard(w, 4), w.shape), w)

def test_real_two_process_data_parallel_matches_one_process():
    import torch.multiprocessing as mp
    from models.example import ddp_demo
    queue = mp.get_context('spawn').Queue()
    mp.spawn(ddp_demo.run, args=(2, queue), nprocs=2, join=True)
    assert queue.get() < 1e-6
