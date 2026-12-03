"""Where the memory goes when training a model (lesson A04): the arithmetic, and a way to measure activations."""
import torch

def training_memory_bytes(n_params: int, trainable_params: int=None, weight_bytes: int=2, grad_bytes: int=2,
                          master_weights: bool=True, adam: bool=True) -> dict:
    """Bytes for weights, gradients and optimizer state (NOT activations).
    Mixed precision: bf16 weights and gradients (2 + 2 bytes), plus fp32 master weights (4) and Adam's m and v (4 + 4) = 16 per trained parameter.
    Frozen parameters (LoRA's base model) only need their weights.
    """
    trainable_params = n_params if trainable_params is None else trainable_params
    return {
        'weights': n_params * weight_bytes,
        'gradients': trainable_params * grad_bytes,
        'master weights': trainable_params * 4 if master_weights else 0,
        'adam m and v': trainable_params * 8 if adam else 0,
    }

def saved_activation_bytes(forward_fn):
    """Run forward_fn() and add up the bytes of every tensor PyTorch keeps for the backward pass.
    Returns (bytes, result of forward_fn). This is the 'activation memory' of the step (it includes the weights that are saved)."""
    seen = {}
    def pack(tensor):
        seen[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = forward_fn()
    return sum(seen.values()), result
