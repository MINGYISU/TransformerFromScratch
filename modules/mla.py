"""Multi-head latent attention (MLA), the attention of DeepSeek-V2 and V3: keys and values are squeezed through a small
shared "latent" vector, and ONLY that latent (plus a few rotary dimensions) is cached. See lessons/3_advanced/02_multi_head_latent_attention.md.
"""
import math
import torch
from .function import rope_cos_sin, apply_rope, softmax
from .module import Module, Linear

class LatentAttention(Module):
    """Per head, a query and key have two parts: a 'content' part (no position) and a small 'rope' part (rotated by position).
        content key / value come from the latent c = W_down x       (latent_dim numbers per token: this is what we cache)
        rope key = rotate(W_kr x)       one small vector per token, shared by all heads (also cached)
    """
    def __init__(self, embed_dim, num_heads, latent_dim, head_dim=None, rope_dim=8, rope_base=10000.0):
        super().__init__()
        self.embed_dim, self.num_heads, self.latent_dim = embed_dim, num_heads, latent_dim
        self.head_dim = head_dim or embed_dim // num_heads          # size of the content part of q, k and v
        self.rope_dim, self.rope_base = rope_dim, rope_base
        H, Dh, Dr = num_heads, self.head_dim, rope_dim
        self.q_content = Linear(embed_dim, H * Dh, bias=False)
        self.q_rope = Linear(embed_dim, H * Dr, bias=False)
        self.kv_down = Linear(embed_dim, latent_dim, bias=False)    # compress
        self.k_up = Linear(latent_dim, H * Dh, bias=False)          # decompress to keys
        self.v_up = Linear(latent_dim, H * Dh, bias=False)          # decompress to values
        self.k_rope = Linear(embed_dim, Dr, bias=False)
        self.o_proj = Linear(H * Dh, embed_dim, bias=False)
    def _param_keys(self): return ('q_content', 'q_rope', 'kv_down', 'k_up', 'v_up', 'k_rope', 'o_proj')
    def _config_keys(self): return ('embed_dim', 'num_heads', 'latent_dim', 'rope_dim') + self._param_keys()

    def cache_per_token(self) -> int:
        """Numbers cached per token and layer: the latent plus the shared rope key (MHA would need 2 * heads * head_dim)."""
        return self.latent_dim + self.rope_dim

    def _project(self, x):
        B, T, _ = x.shape
        H, Dh, Dr = self.num_heads, self.head_dim, self.rope_dim
        cos, sin = rope_cos_sin(torch.arange(T), Dr, self.rope_base)
        q_c = self.q_content(x).view(B, T, H, Dh).transpose(1, 2)                          # [B, H, T, Dh]
        q_r = apply_rope(self.q_rope(x).view(B, T, H, Dr).transpose(1, 2), cos, sin)       # [B, H, T, Dr]
        latent = self.kv_down(x)                                                           # [B, T, latent]   <- cached
        k_r = apply_rope(self.k_rope(x).unsqueeze(1), cos, sin)                            # [B, 1, T, Dr]    <- cached
        return q_c, q_r, latent, k_r

    def forward(self, x):
        """The straightforward way: decompress the latent into full keys and values, then do normal attention."""
        B, T, _ = x.shape
        H, Dh, Dr = self.num_heads, self.head_dim, self.rope_dim
        q_c, q_r, latent, k_r = self._project(x)
        k_c = self.k_up(latent).view(B, T, H, Dh).transpose(1, 2)
        v = self.v_up(latent).view(B, T, H, Dh).transpose(1, 2)
        scores = (q_c @ k_c.transpose(-2, -1) + q_r @ k_r.transpose(-2, -1)) / math.sqrt(Dh + Dr)
        scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), -float('inf'))
        out = softmax(scores) @ v
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * Dh))

    def forward_absorbed(self, x):
        """Same result without ever building the full keys and values: fold the up-projections into the query and the output.
            q_c . (W_uk c)  =  (W_uk^T q_c) . c          and          sum_j a_j (W_uv c_j)  =  W_uv (sum_j a_j c_j)
        Attention then runs directly on the small latents."""
        B, T, _ = x.shape
        H, Dh, Dr, R = self.num_heads, self.head_dim, self.rope_dim, self.latent_dim
        q_c, q_r, latent, k_r = self._project(x)
        W_uk = self.k_up.W.view(H, Dh, R)                                                  # [H, Dh, R]
        W_uv = self.v_up.W.view(H, Dh, R)
        q_latent = torch.einsum('bhtd,hdr->bhtr', q_c, W_uk)                               # the query, moved into latent space
        scores = (q_latent @ latent.unsqueeze(1).transpose(-2, -1) + q_r @ k_r.transpose(-2, -1)) / math.sqrt(Dh + Dr)
        scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), -float('inf'))
        mixed = softmax(scores) @ latent.unsqueeze(1)                                      # [B, H, T, R]: mix the latents themselves
        out = torch.einsum('bhtr,hdr->bhtd', mixed, W_uv)                                  # decompress once, at the end
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * Dh))
