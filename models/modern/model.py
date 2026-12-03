"""ModernGPT: MyGPT rebuilt the way LLaMA and Qwen are built. Compared with MyGPT (lesson I17):
LayerNorm -> RMSNorm, position table -> RoPE inside attention, GELU feed-forward -> SwiGLU, no bias terms.
"""
import torch
from modules.module import Module, ModuleList, Parameter
from modules.module import LayerNorm
from modules.modern import ModernBlock, RMSNorm
from modules.mla import LatentAttention
from models.example.tokenizer import MyGptTokenizer
from models.example.model import MyGPT

class ModernGPT(MyGPT):
    """Same interface as MyGPT (tokenizer, __call__, generate, save/load), different insides.
    The options swap single pieces back to the classic ones, so each can be tested alone (lessons I14-I16):
        norm 'rms' | 'layer',   position 'rope' | 'learned',   ffn 'swiglu' | 'gelu'
        num_kv_heads (lesson A01), latent_dim (latent attention, lesson A02), ffn_factory (mixture of experts, lesson A03)
    """
    def __init__(self, max_seq_length: int, embed_dim, num_layers, num_heads, num_kv_heads=None, hidden_dim=None,
                 norm: str='rms', position: str='rope', ffn: str='swiglu', latent_dim: int=None, ffn_factory=None, *args, **kwargs):
        Module.__init__(self)
        self.tokenizer = MyGptTokenizer()
        self.vocab_size = self.tokenizer.vocab_size()
        self.max_seq_length, self.embed_dim, self.num_layers, self.num_heads = max_seq_length, embed_dim, num_layers, num_heads
        self.position = position
        self.token_embed = Parameter(torch.randn(self.vocab_size, embed_dim) * 0.02)
        if position == 'learned':                      # the GPT-2 way: a table with one vector per position
            self.pos_embed = Parameter(torch.randn(max_seq_length, embed_dim) * 0.02)
        def make_block():
            attn = LatentAttention(embed_dim, num_heads, latent_dim) if latent_dim else None           # lesson A02
            block_ffn = ffn_factory() if ffn_factory else ffn                                          # a mixture of experts (lesson A03)
            return ModernBlock(embed_dim, num_heads, num_kv_heads, hidden_dim, ffn=block_ffn, norm=norm,
                               use_rope=(position == 'rope'), attn=attn)
        self.blocks = ModuleList([make_block() for _ in range(num_layers)])
        self.ln_f = RMSNorm(embed_dim) if norm == 'rms' else LayerNorm(embed_dim)

    def _param_keys(self):
        return ('token_embed', 'pos_embed', 'blocks', 'ln_f') if self.position == 'learned' else ('token_embed', 'blocks', 'ln_f')

    def encode(self, input_ids):
        x = self.token_embed[input_ids]
        return x + self.pos_embed[:x.shape[1]] if self.position == 'learned' else x     # with RoPE, positions enter inside attention
