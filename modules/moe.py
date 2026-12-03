"""Mixture of experts (MoE): many feed-forward 'experts'; a router sends each token to only a few of them.
See lessons/3_advanced/03_mixture_of_experts.md.
"""
import torch
from .function import softmax
from .module import Module, ModuleList, Linear
from .modern import SwiGLU

class MoE(Module):
    """A drop-in replacement for the feed-forward layer.
        router:   a linear layer that scores every routed expert for every token
        top_k:    how many routed experts each token uses
        n_shared: extra experts that EVERY token uses (they learn what is common to all tokens)
        gate:     'softmax' (Mixtral) or 'sigmoid' (DeepSeek-V3): how scores become mixing weights
        balance:  'none', 'aux' (an extra loss, read it from .aux_loss) or 'bias' (DeepSeek-V3: a bias on the SELECTION scores, call update_bias())
    """
    def __init__(self, embed_dim, hidden_dim, n_routed=4, top_k=2, n_shared=0, gate='softmax', balance='none'):
        super().__init__()
        self.embed_dim, self.n_routed, self.top_k, self.gate, self.balance = embed_dim, n_routed, top_k, gate, balance
        self.router = Linear(embed_dim, n_routed, bias=False)
        self.experts = ModuleList([SwiGLU(embed_dim, hidden_dim) for _ in range(n_routed)])
        self.shared = ModuleList([SwiGLU(embed_dim, hidden_dim) for _ in range(n_shared)]) if n_shared else None
        self.selection_bias = torch.zeros(n_routed)           # only used when balance='bias'
        self.aux_loss = torch.tensor(0.0)
        self.last_counts = torch.zeros(n_routed)              # how many tokens each expert got in the last forward pass
    def _param_keys(self): return ('router', 'experts', 'shared') if self.shared is not None else ('router', 'experts')
    def _config_keys(self): return ('embed_dim', 'n_routed', 'top_k') + self._param_keys()

    def forward(self, x):
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])                                      # [N, E]: routing treats every token on its own
        scores = self.router(tokens)                                           # [N, n_routed]
        affinity = softmax(scores) if self.gate == 'softmax' else torch.sigmoid(scores)
        selection = affinity + (self.selection_bias if self.balance == 'bias' else 0)   # the bias changes WHO is picked...
        chosen = selection.topk(self.top_k, dim=-1).indices                    # [N, top_k]
        weights = affinity.gather(-1, chosen)                                  # ...but not the mixing weights
        weights = weights / weights.sum(dim=-1, keepdim=True)                  # the chosen weights add up to 1

        out = torch.zeros_like(tokens)
        counts = torch.zeros(self.n_routed)
        for e, expert in enumerate(self.experts.modules):
            rows, slot = (chosen == e).nonzero(as_tuple=True)                  # which tokens picked expert e, and in which slot
            counts[e] = len(rows)
            if len(rows):
                out = out.index_add(0, rows, weights[rows, slot].unsqueeze(-1) * expert(tokens[rows]))
        if self.shared is not None:
            for expert in self.shared.modules:
                out = out + expert(tokens)
        self.last_counts = counts
        # auxiliary loss (Switch Transformer): n * sum_e (share of tokens sent to e) * (average router probability of e).
        # It is 1 when the load is perfectly even, and grows when a few experts take everything.
        fraction = counts / (len(tokens) * self.top_k)
        self.aux_loss = self.n_routed * (fraction * softmax(scores).mean(dim=0)).sum()
        return out.reshape(shape)

    @torch.no_grad()
    def update_bias(self, speed: float=0.01):
        """DeepSeek-V3's load balancing without a loss: make overloaded experts a little less attractive, underloaded ones more."""
        self.selection_bias += speed * torch.sign(self.last_counts.mean() - self.last_counts)
