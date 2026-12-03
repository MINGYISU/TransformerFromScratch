"""Images as tokens (lesson A07)."""
import random
import torch
from models.example.vit import patchify, TinyViT, make_batch, make_image, CLASSES

def test_patchify_matches_torch_unfold():
    x = torch.randn(2, 3, 12, 12)
    ref = torch.nn.functional.unfold(x, kernel_size=4, stride=4)         # [B, C*4*4, N], pixels of a patch ordered channel-first
    ref = ref.transpose(1, 2).reshape(2, 9, 3, 4, 4).permute(0, 1, 3, 4, 2).reshape(2, 9, 48)
    assert torch.equal(patchify(x, 4), ref)

def test_every_pixel_lands_in_exactly_one_patch():
    x = torch.randn(1, 3, 12, 12)
    assert torch.allclose(patchify(x, 4).sum(), x.sum(), atol=1e-4) and patchify(x, 4).shape == (1, 9, 48)

def _swap_two_patches(x, a=(0, 0), b=(2, 1), p=4):
    y = x.clone()
    ra, rb = slice(a[0] * p, a[0] * p + p), slice(b[0] * p, b[0] * p + p)
    ca, cb = slice(a[1] * p, a[1] * p + p), slice(b[1] * p, b[1] * p + p)
    y[..., ra, ca], y[..., rb, cb] = x[..., rb, cb].clone(), x[..., ra, ca].clone()
    return y

def test_without_positions_the_model_cannot_tell_patch_order():
    torch.manual_seed(0)
    images, _ = make_batch(4, random.Random(0))
    shuffled = _swap_two_patches(images)
    assert not torch.equal(images, shuffled)
    flat = TinyViT(use_position=False)
    assert torch.allclose(flat(images), flat(shuffled), atol=1e-5)          # same set of patches -> same answer
    placed = TinyViT(use_position=True)
    assert not torch.allclose(placed(images), placed(shuffled), atol=1e-5)

def test_images_have_the_right_colour_and_shape():
    rng = random.Random(0)
    red = make_image('red', 'square', rng, noise=0.0)
    assert red.shape == (3, 12, 12) and red[0].sum() == 16 and red[1:].sum() == 0
    assert len(CLASSES) == 12
