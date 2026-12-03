"""A tiny vision transformer on synthetic images (lessons A07, A08). No real images: we draw them.
An image is a 12x12 grid of RGB pixels holding one coloured shape at a random place, plus noise.
"""
import random
import torch
from modules.module import Module, ModuleList, Parameter, Linear
from modules.modern import ModernBlock, RMSNorm
from modules.function import log_softmax

SHAPES = ['square', 'hbar', 'vbar', 'diagonal']
COLORS = {'red': (1., 0., 0.), 'green': (0., 1., 0.), 'blue': (0., 0., 1.)}
CLASSES = [(c, s) for c in COLORS for s in SHAPES]             # 12 classes, like 'red square'

def make_image(color: str, shape: str, rng: random.Random, size: int=12, noise: float=0.1) -> torch.Tensor:
    """[3, size, size]: a black picture, one shape of the given colour at a random place, and a little noise."""
    mask = torch.zeros(size, size)
    n = 6 if shape in ('hbar', 'vbar', 'diagonal') else 4              # the shape fits in n x n pixels (a bar is n long, 1 thick)
    top, left = rng.randrange(size - n + 1), rng.randrange(size - n + 1)
    if shape == 'square':
        mask[top:top + n, left:left + n] = 1
    elif shape == 'hbar':
        mask[top + rng.randrange(n), left:left + n] = 1
    elif shape == 'vbar':
        mask[top:top + n, left + rng.randrange(n)] = 1
    else:
        for i in range(n):
            mask[top + i, left + i] = 1
    rgb = torch.tensor(COLORS[color]).view(3, 1, 1)
    return (rgb * mask).clamp(0, 1) + noise * torch.rand(3, size, size)

def make_batch(n: int, rng: random.Random):
    """n random images and their class numbers (index into CLASSES)."""
    labels = [rng.randrange(len(CLASSES)) for _ in range(n)]
    return torch.stack([make_image(*CLASSES[k], rng) for k in labels]), torch.tensor(labels)

def make_quadrant_batch(n: int, rng: random.Random):
    """A red 3x3 square at a random place; the label says which quarter of the picture it is in (0..3: top-left, top-right, bottom-left, bottom-right).
    The colour and the shape say nothing here: only WHERE the patches are matters."""
    images, labels = [], []
    for _ in range(n):
        top, left = (rng.choice([0, 1, 2, 3, 6, 7, 8]) for _ in range(2))      # a 3x3 square never crosses the middle line
        image = 0.1 * torch.rand(3, 12, 12)
        image[0, top:top + 3, left:left + 3] += 1
        images.append(image)
        labels.append(2 * (top >= 6) + (left >= 6))
    return torch.stack(images), torch.tensor(labels)

def patchify(images: torch.Tensor, patch: int=4) -> torch.Tensor:
    """[B, C, H, W] -> [B, (H/patch)*(W/patch), patch*patch*C]: cut the picture into squares and flatten each one into a row of numbers."""
    B, C, H, W = images.shape
    x = images.view(B, C, H // patch, patch, W // patch, patch)        # split each side into (which patch, which pixel inside it)
    x = x.permute(0, 2, 4, 3, 5, 1)                                    # [B, patch row, patch col, pixel row, pixel col, C]
    return x.reshape(B, (H // patch) * (W // patch), patch * patch * C)

class TinyViT(Module):
    """image -> patches -> linear embedding (+ position) -> [CLS] + patches through bidirectional blocks -> class scores."""
    def __init__(self, embed_dim=32, num_layers=2, num_heads=2, patch=4, image_size=12, num_classes=len(CLASSES), use_position=True):
        super().__init__()
        self.patch, self.embed_dim, self.use_position = patch, embed_dim, use_position
        n_patches = (image_size // patch) ** 2
        self.patch_embed = Linear(patch * patch * 3, embed_dim)                # the 'token embedding' of images: a linear layer on raw pixels
        self.cls = Parameter(torch.randn(1, 1, embed_dim) * 0.02)              # a learned extra token that gathers the answer
        self.pos_embed = Parameter(torch.randn(n_patches + 1, embed_dim) * 0.02)
        self.blocks = ModuleList([ModernBlock(embed_dim, num_heads, causal=False, use_rope=False) for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.head = Linear(embed_dim, num_classes)

    def _param_keys(self): return ('patch_embed', 'cls', 'pos_embed', 'blocks', 'norm', 'head')
    def _config_keys(self): return self._param_keys()

    def features(self, images):
        """[B, 3, H, W] -> [B, 1 + patches, E] (position 0 is the [CLS] token)."""
        x = self.patch_embed(patchify(images, self.patch))                    # [B, N, E]
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)            # [B, 1+N, E]
        if self.use_position:
            x = x + self.pos_embed
        return self.norm(self.blocks(x))

    def embed(self, images):
        """One vector per image: the output at [CLS]. Unit length (used in lesson A08)."""
        v = self.features(images)[:, 0]
        return v / v.norm(dim=-1, keepdim=True)

    def forward(self, images):
        return self.head(self.features(images)[:, 0])                         # class scores [B, num_classes]

def train_classifier(model, steps=300, batch_size=32, lr=2e-3, seed=0, batch_fn=make_batch):
    from modules.optim import AdamW
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for _ in range(steps):
        images, labels = batch_fn(batch_size, rng)
        loss = -log_softmax(model(images))[torch.arange(len(labels)), labels].mean()
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return history

def accuracy(model, n=300, seed=999, batch_fn=make_batch):
    images, labels = batch_fn(n, random.Random(seed))
    with torch.no_grad():
        return (model(images).argmax(-1) == labels).float().mean().item()

if __name__ == '__main__':      # the numbers in lesson A07 (about 1 minute); also saved to vit_results.json
    import statistics
    from modules.results import save_results
    saved = {}
    def run(name, task, **kw):
        runs = []
        for seed in range(3):
            torch.manual_seed(seed)
            fn, k = (make_batch, len(CLASSES)) if task == 'class' else (make_quadrant_batch, 4)
            m = TinyViT(num_classes=k, **kw)
            losses = train_classifier(m, seed=seed, batch_fn=fn)
            runs.append({'seed': seed, 'accuracy': accuracy(m, batch_fn=fn), 'losses': losses})
        saved[f'{task}: {name}'] = runs
        print(f"{task:9s} {name:26s} accuracy {statistics.mean(r['accuracy'] for r in runs):.2f}")
    for task in ('class', 'quadrant'):
        run('patch 4, with positions', task)
        run('patch 4, NO positions', task, use_position=False)
    for patch in (2, 6, 12):
        run(f'patch {patch}', 'class', patch=patch)
    save_results(__file__, saved)
