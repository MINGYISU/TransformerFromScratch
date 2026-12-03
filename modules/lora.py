"""LoRA (low-rank adaptation): freeze a trained weight matrix W and learn a small correction B @ A next to it.
    y = W x + (alpha / r) * B (A x)         A: [r, in], B: [out, r], r much smaller than in and out
See lessons/2_intermediate/20_lora.md.
"""
import math
import torch
from .module import Module, Parameter, Linear

class LoRALinear(Module):
    def __init__(self, base: Linear, r: int, alpha: float=None):
        super().__init__()
        self.base, self.r = base, r
        self.scaling = (alpha if alpha is not None else r) / r
        for p in base.parameters():
            p.requires_grad_(False)                                   # the original weights never change
        # A starts random and B starts at ZERO, so at the start B @ A = 0 and the model is exactly the base model
        self.A = Parameter(torch.empty(r, base.in_features).uniform_(-1, 1) / math.sqrt(base.in_features))
        self.B = Parameter(torch.zeros(base.out_features, r))
    def _param_keys(self): return ('base', 'A', 'B')
    def _config_keys(self): return ('r', 'scaling') + self._param_keys()

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scaling      # two skinny matmuls, never the full B @ A

    # Our attention code reads `.W` and `.b` of its Linear layers, so a LoRALinear offers the same two names:
    @property
    def W(self): return self.base.W + self.scaling * (self.B @ self.A)          # the effective weight: W + (alpha/r) B A
    @property
    def b(self): return self.base.b

    def merge(self) -> Linear:
        """Fold the correction into the weight: a plain Linear again, with no extra cost at inference."""
        merged = Linear(self.base.in_features, self.base.out_features, bias=self.base.b is not None)
        merged.W = Parameter(self.W.detach().clone())
        if self.base.b is not None:
            merged.b = Parameter(self.base.b.detach().clone())
        return merged

TARGETS = ('qkv_proj', 'out_proj', 'fc1', 'fc2')

def _owners(model):
    for block in model.blocks.modules:
        for part in (block.attn, block.mlp):
            for name in TARGETS:
                if hasattr(part, name):
                    yield part, name

def apply_lora(model, r: int=4, alpha: float=None):
    """Freeze the whole model, then put a LoRA next to every attention and feed-forward matrix."""
    for p in model.parameters():
        p.requires_grad_(False)
    for part, name in _owners(model):
        setattr(part, name, LoRALinear(getattr(part, name), r, alpha))
    return model

def merge_lora(model):
    for part, name in _owners(model):
        layer = getattr(part, name)
        if isinstance(layer, LoRALinear):
            setattr(part, name, layer.merge())
    return model

def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]

def count_parameters(model):
    """(trainable, total)"""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)
