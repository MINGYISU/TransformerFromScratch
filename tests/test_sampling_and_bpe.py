"""Sampling filters vs Hugging Face's, and BPE vs hand calculations."""
import pytest
import torch
from modules.function import softmax
from modules.sampling import apply_temperature, top_k_filter, top_p_filter, next_token_probs
from models.example.bpe import train_bpe, BPETokenizer, merge_pair
from models.example.model import MyGPT

torch.manual_seed(0)
logits = torch.randn(4, 50) * 3

def test_temperature_matches_hf():
    warpers = pytest.importorskip('transformers.generation.logits_process')
    ref = warpers.TemperatureLogitsWarper(0.7)(None, logits.clone())
    assert torch.allclose(apply_temperature(logits, 0.7), ref)

def test_top_k_matches_hf():
    warpers = pytest.importorskip('transformers.generation.logits_process')
    ref = warpers.TopKLogitsWarper(5)(None, logits.clone())
    assert torch.equal(top_k_filter(logits, 5), ref)

def test_top_p_matches_hf():
    warpers = pytest.importorskip('transformers.generation.logits_process')
    ref = warpers.TopPLogitsWarper(0.9)(None, logits.clone())
    assert torch.equal(torch.isinf(top_p_filter(logits, 0.9)), torch.isinf(ref))

def test_top_p_by_hand():
    probs = torch.tensor([[0.50, 0.30, 0.10, 0.06, 0.04]])
    out = softmax(top_p_filter(probs.log(), 0.9))
    assert torch.allclose(out, torch.tensor([[0.5 / 0.9, 0.3 / 0.9, 0.1 / 0.9, 0., 0.]]), atol=1e-6)

def test_top_p_always_keeps_the_best_token():
    assert not torch.isinf(top_p_filter(logits, 1e-9).max(dim=-1).values).any()

def test_generate_accepts_sampling_arguments():
    model = MyGPT(max_seq_length=20, embed_dim=16, num_layers=1, num_heads=2)
    ids, _ = model.tokenizer.tokenize(['a', 'b'], add_eos=False)
    out = model.generate(ids, max_new_tokens=3, temperature=0.8, top_k=5, top_p=0.9)
    assert out.shape == (2, 4)

def test_bpe_matches_the_classic_example():
    text = 'low ' * 5 + 'lower ' * 2 + 'newest ' * 6 + 'widest ' * 3
    assert train_bpe(text, 4) == [('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w')]
    assert BPETokenizer.train(text, 10).split('lowest') == ['low', 'est']

def test_bpe_roundtrip_and_shorter_sequences():
    text = 'banana bandana cabana ' * 3
    chars, merged = BPETokenizer.train(text, 0), BPETokenizer.train(text, 6)
    for word in ('banana', 'cabana', 'bandana'):
        assert merged.decode_word(merged.encode(word)) == word
    assert len(merged.encode('banana')) < len(chars.encode('banana'))

def test_merge_pair():
    assert merge_pair(tuple('aaab'), ('a', 'a')) == ('aa', 'a', 'b')

def test_kv_cache_matches_full_forward_and_generation():
    from models.example.kv_cache import forward_cached, generate_cached
    torch.manual_seed(0)
    model = MyGPT(max_seq_length=60, embed_dim=32, num_layers=2, num_heads=2)
    ids, _ = model.tokenizer.tokenize(['apple', 'fig'], add_eos=False)
    full = model(ids)
    a, cache = forward_cached(model, ids[:, :3])
    b, cache = forward_cached(model, ids[:, 3:], cache)
    assert torch.allclose(torch.cat([a, b], dim=1), full, atol=1e-5)
    one, _ = model.tokenizer.tokenize(['ba'], add_eos=False)
    with torch.no_grad():
        assert torch.equal(model.generate(one, max_new_tokens=20, greedy=True), generate_cached(model, one, max_new_tokens=20))
