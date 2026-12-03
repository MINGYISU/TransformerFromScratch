import copy
import torch
from modules.module import Linear
from modules.lora import LoRALinear, apply_lora, merge_lora, count_parameters, trainable_parameters
from models.example.model import MyGPT
from models.example.lora_task import NEW_FRUITS, finetune, old_loss

torch.manual_seed(0)

def test_lora_starts_exactly_at_the_base_model():
    base = Linear(8, 6)
    x = torch.randn(4, 8)
    assert torch.allclose(LoRALinear(base, r=2)(x), base(x))

def test_forward_matches_formula_and_merge():
    base = Linear(8, 6)
    lora = LoRALinear(base, r=2, alpha=4)
    lora.B.data = torch.randn(6, 2)
    x = torch.randn(4, 8)
    expected = x @ (base.W + (4 / 2) * lora.B @ lora.A).T + base.b
    assert torch.allclose(lora(x), expected, atol=1e-5)
    assert torch.allclose(lora.merge()(x), expected, atol=1e-5)

def test_only_A_and_B_get_gradients():
    model = apply_lora(MyGPT(max_seq_length=20, embed_dim=16, num_layers=1, num_heads=2), r=2)
    ids, _ = model.tokenizer.tokenize(['apple'])
    model(ids).sum().backward()
    assert model.token_embed.grad is None and model.blocks.modules[0].attn.qkv_proj.base.W.grad is None
    assert model.blocks.modules[0].attn.qkv_proj.A.grad is not None
    assert all(p.requires_grad for p in trainable_parameters(model))

def test_parameter_counts_and_merge_of_a_whole_model():
    model = MyGPT(max_seq_length=20, embed_dim=16, num_layers=2, num_heads=2)
    total = count_parameters(model)[1]
    apply_lora(model, r=2)
    trainable, total_with_lora = count_parameters(model)
    assert trainable == 2 * (2 * (16 + 48) + 2 * (16 + 16) + 2 * (16 + 64) + 2 * (64 + 16)) and total_with_lora == total + trainable
    for block in model.blocks.modules:
        block.attn.qkv_proj.B.data.normal_()
    ids, _ = model.tokenizer.tokenize(['apple'])
    before = model(ids)
    merge_lora(model)
    assert torch.allclose(model(ids), before, atol=1e-5) and count_parameters(model)[1] == total      # back to the original size

def test_lora_can_learn_new_words():
    torch.manual_seed(0)
    from models.example.train import train
    model = train(steps=300, save_dir=None, verbose=False)
    apply_lora(model, r=4)
    ids, _ = model.tokenizer.tokenize(NEW_FRUITS)
    loss = lambda: torch.nn.functional.cross_entropy(model(ids[:, :-1]).reshape(-1, model.vocab_size), ids[:, 1:].reshape(-1), ignore_index=0).item()
    before = loss()
    finetune(model, NEW_FRUITS, steps=150)
    assert loss() < before * 0.5
