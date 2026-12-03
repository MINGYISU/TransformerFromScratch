"""CLIP in miniature (lesson A08)."""
import torch
from models.example.clip import clip_loss, build, train_clip, evaluate, TRAIN_CAPTIONS, HELD_OUT, CAPTIONS
from models.example.embedder import info_nce

def test_clip_loss_is_the_average_of_the_row_and_column_losses():
    torch.manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    # rows of the table: image -> text. columns: text -> image. Torch's own cross-entropy is the answer key.
    sims = a @ b.T / 0.1
    target = torch.arange(5)
    expected = (torch.nn.functional.cross_entropy(sims, target) + torch.nn.functional.cross_entropy(sims.T, target)) / 2
    assert torch.allclose(clip_loss(a, b, 0.1), expected, atol=1e-5)

def test_a_perfect_pairing_has_a_small_loss_and_a_swapped_one_a_big_loss():
    e = torch.eye(4)
    assert clip_loss(e, e, 0.05) < 1e-3
    assert clip_loss(e, e.roll(1, 0), 0.05) > 5

def test_held_out_captions_are_not_in_training():
    assert not set(HELD_OUT) & set(TRAIN_CAPTIONS) and len(CAPTIONS) == 12 and len(TRAIN_CAPTIONS) == 9

def test_training_teaches_the_pairing():
    vm, tm = build(0)
    before = evaluate(vm, tm, TRAIN_CAPTIONS, n_per_caption=5)['image->text']
    train_clip(vm, tm, steps=150, seed=0)
    after = evaluate(vm, tm, TRAIN_CAPTIONS, n_per_caption=5)['image->text']
    assert after > 0.4 and after > before + 0.2
