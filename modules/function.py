import torch
import math

def relu(x: torch.Tensor) -> torch.Tensor:
    """max(0, x): keep positives, zero out negatives"""
    return torch.clamp(x, min=0)

def gelu(x: torch.Tensor) -> torch.Tensor:
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def softmax(x: torch.Tensor) -> torch.Tensor:
    """softmax() function along the last dimension
    """
    e_x = torch.exp(x - torch.max(x, dim=-1, keepdim=True).values)
    return e_x / torch.sum(e_x, dim=-1, keepdim=True)

def log_softmax(x: torch.Tensor) -> torch.Tensor:
    """log(softmax(x)) along the last dimension, computed without ever taking log(0):
    log(e^x_i / sum_j e^x_j) = x_i - log(sum_j e^x_j)
    """
    x = x - torch.max(x, dim=-1, keepdim=True).values
    return x - torch.log(torch.sum(torch.exp(x), dim=-1, keepdim=True))

def log_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """log(1 / (1 + e^-x)), computed without overflow for very negative or very positive x:
    log σ(x) = min(x, 0) - log(1 + e^-|x|)
    """
    return torch.clamp(x, max=0) - torch.log1p(torch.exp(-x.abs()))

def dropout(x: torch.Tensor, p: float, training: bool=True) -> torch.Tensor:
    """Randomly set a fraction p of the numbers to 0 during training, and scale the rest up
    by 1/(1-p) so the average stays the same. Does nothing when not training.
    """
    if not training or p == 0.0:
        return x
    keep = (torch.rand_like(x) >= p).to(x.dtype)  # 1 = keep, 0 = drop
    return x * keep / (1.0 - p)

def layer_norm(
        x: torch.Tensor, 
        gamma: torch.Tensor, 
        beta: torch.Tensor, 
        eps: float=1e-5
) -> torch.Tensor:
    """Layer Normalization
    Args:
        x: torch.Tensor of shape [..., features]
        gamma: torch.Tensor of shape [features]
        beta: torch.Tensor of shape [features]
        eps: float, small value to avoid division by zero
    Returns:
        torch.Tensor of same shape as x
    """
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    # use reciprocal sqrt for numerical stability and clarity
    inv_std = torch.rsqrt(var + eps)
    return gamma * (x - mean) * inv_std + beta

def linear(
        x: torch.Tensor, 
        weight: torch.Tensor, 
        bias: torch.Tensor=None
) -> torch.Tensor:
    """Linear transformation: Wx + b
    Args:
        x: torch.Tensor of shape [..., in_features]
        weight: torch.Tensor of shape [out_features, in_features]
        bias: torch.Tensor of shape [out_features] or None
    Returns:
        torch.Tensor of shape [..., out_features]
    """
    out = x @ weight.T
    return out + bias if bias is not None else out

def ffn(
        x: torch.Tensor, 
        W1: torch.Tensor, b1: torch.Tensor, 
        W2: torch.Tensor, b2: torch.Tensor
) -> torch.Tensor:
    """Feed-Forward Network with GELU activation: (GELU(xW1 + b1))W2 + b2
    Args:
        x: torch.Tensor of shape [batch size, sequence length, embed_dim]
        W1: Weights of first layer, shape [hidden_dim, embed_dim]
        b1: bias of first layer, shape [hidden_dim]
        W2: weights of second layer, shape [embed_dim, hidden_dim]
        b2: bias of second layer, shape [embed_dim]
    Returns:
        torch.Tensor of shape [batch size, sequence length, embed_dim]
    """
    return linear(gelu(linear(x, weight=W1, bias=b1)), weight=W2, bias=b2)

def attention(
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor, 
        mask: torch.Tensor=None
) -> torch.Tensor:
    """Attention is all you need. """
    d_k = Q.shape[-1]

    # raw query attention scores (what to attend)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    scores = scores.masked_fill(mask, -float('inf')) if mask is not None else scores

    # apply softmax to form a prob distribution
    weights = softmax(scores)

    # compute (result of attention)
    output = weights @ V
    return output

def mha(
        x: torch.Tensor, 
        W_qkv: torch.Tensor, b_qkv: torch.Tensor, 
        W_out: torch.Tensor, b_out: torch.Tensor,
        num_heads: int, 
) -> torch.Tensor:
    """Causal Multi-Head Self-Attention
    Terminologies:
        B: batch size
        T: sequence length
        E: embedding dimension
        H: number of heads
        Dh: dimension per head = E / num_heads"""
    B, T, E = x.shape # [B, T, E]
    head_dim = E // num_heads

    # qkv projection, [B, T, E] -> [B, T, 3*E]
    x = linear(x, weight=W_qkv, bias=b_qkv)

    # split [B, T, 3*E] into qkv, each with size [B, T, E]
    # [B, T, 3*E] -> 3 x [B, T, E], corresponding to q, k, v
    Q, K, V = torch.chunk(x, 3, dim=-1)

    # split into multiple heads
    # [B, T, E] -> [B, T, H, Dh]
    Q, K, V = (a.view(B, T, num_heads, head_dim) for a in (Q, K, V))

    # prevent preceding tokens attending to tokens afterwards 
    # True = "not allowed to look" (the upper triangle, i.e. the future)
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)  # [T, T]

    # Purpose: compute attn scores for all heads at once (vectorized) and concat embeddings back to original [T, E] size
        # view(B, T, H, Dh): reshape QKV of shape [B, T, E (== H*Dh)] -> [B, T, H, Dh]
        # permute(0, 2, 1, 3): change to [B, H, T, Dh]
        # contiguous(): make sure the tensor is stored in a contiguous chunk of memory (for efficiency)
        # view(B * num_heads, T, head_dim): merge B and H dims -> [B*H, T, Dh], since attention function expects 3D tensors
        # Author's note: you can also keep B and H dims separate and modify line 49 from attention function to handle 4D tensors, but this is more efficient
    Q, K, V = (a.view(B, T, num_heads, head_dim)
               .permute(0, 2, 1, 3).contiguous()
               .view(B * num_heads, T, head_dim) 
               for a in (Q, K, V))

    # compute attention for all heads in one call
    x = attention(Q, K, V, mask=causal_mask)  # returns [B*num_heads, T, head_dim]

    # Purpose: reshape the output back to orig size, which is [B, T, E]
        # view(B, num_heads, T, head_dim): reshape [B*H, T, Dh] back to [B, H, T, Dh]
        # permute(0, 2, 1, 3): change to [B, T, H, Dh]
        # view(B, T, E): merge H and Dh dims back to E: [B, T, H, Dh] -> [B, T, E (== H*Dh)]
    x = x.view(B, num_heads, T, head_dim) \
            .permute(0, 2, 1, 3).contiguous() \
            .view(B, T, E)

    # final output projection
    return linear(x, weight=W_out, bias=b_out)

# ---------- the pieces of modern LLMs (LLaMA, Qwen, DeepSeek): see lessons I14-I17 ----------

def silu(x: torch.Tensor) -> torch.Tensor:
    """x * sigmoid(x): a smooth ReLU, also called swish."""
    return x * torch.sigmoid(x)

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    """RMSNorm: divide by the root-mean-square of the features. No mean subtraction, no bias.
    x [..., features], weight [features]. See lessons/2_intermediate/14_rmsnorm.md.
    """
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * x * rms

def rope_cos_sin(positions: torch.Tensor, head_dim: int, base: float=10000.0):
    """The rotation angles for rotary position embeddings. positions [T] -> cos, sin of shape [T, head_dim].
    Feature pair i (i = 0 .. head_dim/2 - 1) rotates by angle  position * base^(-2i/head_dim):
    fast-turning pairs tell neighbours apart, slow-turning pairs tell far-away tokens apart.
    """
    freqs = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim)       # [head_dim/2]
    angles = positions.float()[:, None] * freqs[None, :]                                  # [T, head_dim/2]
    angles = torch.cat([angles, angles], dim=-1)                                          # [T, head_dim]
    return angles.cos(), angles.sin()

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1), where x1 and x2 are the two halves of the last dimension."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (x_i, x_{i+half}) pair of every query/key vector by its position's angle.
    x [..., T, head_dim], cos/sin [T, head_dim]. See lessons/2_intermediate/15_rope.md.
    """
    return x * cos + rotate_half(x) * sin

def swiglu(x: torch.Tensor, W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor) -> torch.Tensor:
    """Gated feed-forward: down( silu(gate(x)) * up(x) ). Weights are [out, in]; no biases.
    See lessons/2_intermediate/16_swiglu.md.
    """
    return linear(silu(linear(x, W_gate)) * linear(x, W_up), W_down)
