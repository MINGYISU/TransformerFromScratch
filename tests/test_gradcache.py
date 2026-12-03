"""GradCache (lesson A06): same gradients as the full batch, less memory."""
import random
import torch
from models.example.model import MyGPT
from models.example.train import FRUITS
from models.example.embedder import make_typo
from models.example.gradcache import full_batch_step, grad_cache_step, peak_activation_bytes

def _setup():
    torch.manual_seed(0)
    model = MyGPT(max_seq_length=50, embed_dim=16, num_layers=2, num_heads=2)
    rng = random.Random(0)
    words = rng.sample(FRUITS, 8)
    return model, [make_typo(w, rng) for w in words], words

def _grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])

def test_gradcache_gives_the_same_gradient_as_the_full_batch():
    model, q, p = _setup()
    loss_full = full_batch_step(model, q, p); g_full = _grads(model).clone()
    loss_gc = grad_cache_step(model, q, p, chunk_size=2); g_gc = _grads(model)
    assert abs(loss_full - loss_gc) < 1e-6
    assert torch.allclose(g_full, g_gc, atol=1e-3)   # float rounding only: the gradients are of size ~10 at temperature 0.05

def test_plain_chunking_is_NOT_the_same():
    """Averaging the losses of small batches gives a different gradient: fewer negatives per row."""
    model, q, p = _setup()
    full_batch_step(model, q, p); g_full = _grads(model).clone()
    total = 0
    for i in range(0, 8, 2):
        full_batch_step(model, q[i:i + 2], p[i:i + 2])
        total = total + _grads(model)
    assert not torch.allclose(g_full, total / 4, atol=1e-3)

def test_chunk_needs_less_memory():
    model, q, p = _setup()
    assert peak_activation_bytes(model, q, p, chunk_size=2) < peak_activation_bytes(model, q, p) / 2
