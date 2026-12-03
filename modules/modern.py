"""The building blocks of modern LLMs (LLaMA, Qwen, DeepSeek) as Modules: RMSNorm, SwiGLU feed-forward, attention
with rotary positions (and optionally shared key/value heads), and the pre-norm block that joins them.
See lessons/2_intermediate/17_modern_block.md.
"""
import math
import torch
from .function import rms_norm, rope_cos_sin, apply_rope, swiglu, softmax, linear
from .module import Module, Parameter, Linear, LayerNorm, FeedForward

class RMSNorm(Module):
    def __init__(self, shape, eps: float=1e-6):
        super().__init__()
        self.shape, self.eps = shape, eps
        self.weight = Parameter(torch.ones(shape))
    def _param_keys(self): return ('weight',)
    def _config_keys(self): return ('shape', 'eps') + self._param_keys()
    def forward(self, x): return rms_norm(x, self.weight, self.eps)

class SwiGLU(Module):
    """Three matrices instead of two: gate, up, down. hidden_dim is usually about (8/3) * embed_dim."""
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.embed_dim, self.hidden_dim = embed_dim, hidden_dim
        self.gate, self.up, self.down = Linear(embed_dim, hidden_dim, bias=False), Linear(embed_dim, hidden_dim, bias=False), Linear(hidden_dim, embed_dim, bias=False)
    def _param_keys(self): return ('gate', 'up', 'down')
    def _config_keys(self): return ('embed_dim', 'hidden_dim') + self._param_keys()
    def forward(self, x): return swiglu(x, self.gate.W, self.up.W, self.down.W)

class RoPEAttention(Module):
    """Multi-head attention with rotary positions. num_kv_heads < num_heads gives grouped-query attention (lesson A01):
    several query heads share one key/value head. No biases. causal=False gives a bidirectional encoder (lesson A07)."""
    def __init__(self, embed_dim, num_heads, num_kv_heads=None, rope_base: float=10000.0, causal: bool=True, use_rope: bool=True):
        super().__init__()
        num_kv_heads = num_kv_heads or num_heads
        assert embed_dim % num_heads == 0 and num_heads % num_kv_heads == 0
        self.embed_dim, self.num_heads, self.num_kv_heads = embed_dim, num_heads, num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.rope_base, self.causal, self.use_rope = rope_base, causal, use_rope
        self.q_proj = Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = Linear(num_heads * self.head_dim, embed_dim, bias=False)
    def _param_keys(self): return ('q_proj', 'k_proj', 'v_proj', 'o_proj')
    def _config_keys(self): return ('embed_dim', 'num_heads', 'num_kv_heads', 'rope_base') + self._param_keys()

    def forward(self, x):
        B, T, _ = x.shape
        H, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)            # [B, H, T, Dh]
        k = self.k_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)          # [B, Hkv, T, Dh]
        v = self.v_proj(x).view(B, T, Hkv, Dh).transpose(1, 2)
        if self.use_rope:
            cos, sin = rope_cos_sin(torch.arange(T), Dh, self.rope_base)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)     # rotate queries and keys (never values)
        k, v = (a.repeat_interleave(H // Hkv, dim=1) for a in (k, v))   # share each kv head with its group of query heads
        scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
        if self.causal:
            scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), -float('inf'))
        out = softmax(scores) @ v                                       # [B, H, T, Dh]
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * Dh))

class ModernBlock(Module):
    """x + attention(norm(x)), then x + feed_forward(norm(x)).
    The defaults are the modern choices; the options let us swap one piece back to the classic one (lessons I14-I17):
        norm: 'rms' (RMSNorm) or 'layer' (LayerNorm)        ffn: 'swiglu' or 'gelu' (GPT-2 style), or any Module (a MoE in lesson A03)
        use_rope: False = no rotary positions (add a position table outside, as GPT-2 does)
        attn: any attention Module (latent attention in lesson A02), instead of RoPEAttention
    """
    def __init__(self, embed_dim, num_heads, num_kv_heads=None, hidden_dim=None, ffn='swiglu', norm='rms',
                 causal: bool=True, use_rope: bool=True, attn=None):
        super().__init__()
        self.embed_dim, self.num_heads = embed_dim, num_heads
        make_norm = RMSNorm if norm == 'rms' else LayerNorm
        self.norm1, self.norm2 = make_norm(embed_dim), make_norm(embed_dim)
        self.attn = attn if attn is not None else RoPEAttention(embed_dim, num_heads, num_kv_heads, causal=causal, use_rope=use_rope)
        if isinstance(ffn, Module):
            self.ffn = ffn
        elif ffn == 'swiglu':
            self.ffn = SwiGLU(embed_dim, hidden_dim or int(8 * embed_dim / 3))      # 3 matrices of 8/3 E  ~  2 matrices of 4 E
        else:
            self.ffn = FeedForward(embed_dim, hidden_dim or 4 * embed_dim)
    def _param_keys(self): return ('norm1', 'attn', 'norm2', 'ffn')
    def _config_keys(self): return ('embed_dim', 'num_heads') + self._param_keys()
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
