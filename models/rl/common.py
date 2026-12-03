"""Shared helpers for the reinforcement-learning lessons (I11-I15, A01-A05): load a trained MyGPT,
let it write fruit names, and score what it wrote.
"""
import copy
import torch
from models.example.model import MyGPT
from models.example.train import FRUITS
from modules.rl import token_log_probs

MODEL_PATH = 'models/saved_models/MyGPT.pkl'
FIRST_LETTERS = sorted({fruit[0] for fruit in FRUITS})   # 'a', 'b', 'c', ... one-letter prompts

def load_model(path: str=MODEL_PATH) -> MyGPT:
    return MyGPT.load(path).to('cpu')

def frozen_copy(model: MyGPT) -> MyGPT:
    """A copy that never trains: the reference model π_ref."""
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref

def sample(model: MyGPT, prompts: list, max_new_tokens: int=12, greedy: bool=False):
    """Let the model complete every prompt (all prompts must have the same length).
    Returns ids [B, T] (prompt + completion, padded with 0 after <EOS>) and the decoded words.
    """
    tok = model.tokenizer
    prompt_ids, _ = tok.tokenize(prompts, add_eos=False)
    with torch.no_grad():
        ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens,
                             eos_token_id=tok.vocabulary['<EOS>'], greedy=greedy)
    return ids, tok.decode(ids.tolist())

def completion_log_probs(model: MyGPT, ids: torch.Tensor, prompt_len: int):
    """log p of every token the model wrote after the prompt (with gradient).
    Returns token log-probs [B, T'], the logits that produced them [B, T', V], and a mask [B, T'] (1 = real token).
    """
    logits = model(ids[:, :-1])[:, prompt_len - 1:]        # the prediction for each completion token
    targets = ids[:, prompt_len:]
    mask = (targets != 0).float()                          # padding after <EOS> doesn't count
    return token_log_probs(logits, targets) * mask, logits, mask

def sequence_log_probs(model: MyGPT, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """log p(whole completion) = sum of its token log-probs.  [B]"""
    token_lp, _, _ = completion_log_probs(model, ids, prompt_len)
    return token_lp.sum(dim=-1)

def is_fruit(word: str) -> float:
    """A reward anyone can check: 1 for a real fruit name, 0 otherwise."""
    return float(word in FRUITS)
