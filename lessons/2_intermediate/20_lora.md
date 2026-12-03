# I20 · LoRA: fine-tuning with a few small matrices

**Track: 🟡 Intermediate**

> In one sentence: to adapt a trained model, **freeze** every weight matrix $W$ and train only a small correction $\frac{\alpha}{r} B A$ next to it, where $A$ and $B$ are
> two skinny matrices, so we train around 1% of the numbers and still reach nearly the quality of training all of them.

## The idea

Fine-tuning a big model ([I18](18_instruction_tuning.md)) changes every weight, and that is expensive: for each number we must keep a gradient and two Adam statistics
([I02](02_momentum_and_adam.md)), about 16 bytes per parameter ([A04](../3_advanced/04_memory_and_precision.md)). And we must store a full copy of the model for every task.

**LoRA** (Hu et al., 2021) is based on an observation: when you fine-tune, the *change* to a weight matrix, $\Delta W$, is usually **low-rank**: it can be described with far fewer numbers than the matrix has.
So instead of learning $\Delta W$ (size $\text{out} \times \text{in}$) directly, learn it as a product of two thin matrices:

```math
y = W x + \frac{\alpha}{r}\, B\,(A x), \qquad A \in \mathbb{R}^{r \times \text{in}},\ B \in \mathbb{R}^{\text{out} \times r},\ r \ll \text{in}, \text{out}
```

- $W$ is **frozen**: it gets no gradient, no optimizer state.
- $A$ starts random, but $B$ starts at **zero**, so $BA = 0$ and training begins *exactly* at the base model.
- $r$ (the **rank**) is how much room the correction has. $\alpha/r$ is a fixed scale that keeps updates comparable when you change $r$.
- Afterwards you can **merge**: $W' = W + \frac{\alpha}{r} BA$. The result is an ordinary layer, with no extra cost at inference. Or keep $A, B$ apart and swap them: one base model, many tiny task adapters.

## By hand

A real attention matrix with $\text{in} = \text{out} = 4096$ has $4096 \times 4096 = 16.8$ million numbers. With $r = 8$, $A$ has $8 \times 4096$ and $B$ has $4096 \times 8$: $65{,}536$ numbers, or **0.4%**.
In our tiny model, `fc1` is $128 \times 32 = 4096$ numbers; with $r = 4$ we train $4 \times (32 + 128) = 640$.

Why two skinny matrices can stand for a big one: each of the $r$ columns of $B$ times the matching row of $A$ is a *rank-1* matrix (an outer product). $BA$ is the sum of $r$ of them.

## Code

[`modules/lora.py`](../../modules/lora.py):

```python
import math
import torch
from modules.module import Module, Parameter, Linear

class MyLoRA(Module):
    def __init__(self, base, r, alpha=None):
        super().__init__()
        self.base, self.scaling = base, (alpha or r) / r
        for p in base.parameters():
            p.requires_grad_(False)                                       # freeze W
        self.A = Parameter(torch.empty(r, base.in_features).uniform_(-1, 1) / math.sqrt(base.in_features))
        self.B = Parameter(torch.zeros(base.out_features, r))             # zero: start as the base model
    def _param_keys(self): return 'base', 'A', 'B'
    def _config_keys(self): return self._param_keys()

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scaling     # two skinny matmuls
```

The real `LoRALinear` also offers `.W` (the merged weight) so our attention code works unchanged, and `merge()`. `apply_lora(model, r)` freezes the whole model and wraps the attention and feed-forward matrices.

## Try it

A job: our fruit model knows 20 fruits. Teach it 10 new ones (`apricot`, `avocado`, `blueberry`, ...) from their first 3 letters.

```python
import copy
from models.example.train import train
from models.example.lora_task import NEW_FRUITS, finetune, knows_new, old_loss
from modules.lora import apply_lora, merge_lora, count_parameters

torch.manual_seed(0)
base = train(steps=600, save_dir=None, verbose=False)
print('before:', knows_new(base), 'of the new fruits')                      # 0.0

model = apply_lora(copy.deepcopy(base), r=8)
trainable, total = count_parameters(model)
print(f'training {trainable} of {total} numbers ({trainable / total:.0%})')      # a tiny model; in a big one it is about 1%

ids, _ = model.tokenizer.tokenize(['apricot'])
print((model(ids) - base(ids)).abs().max().item())                          # 0.0: B starts at zero, same model

finetune(model, NEW_FRUITS, steps=300)
print('after LoRA:', knows_new(model))                                      # 0.9 here (1.0 in the table below, which averages 3 runs)

before_merge = model(ids)
merge_lora(model)                                                           # fold B @ A into W
print((model(ids) - before_merge).abs().max().item())                       # about 0 (tiny rounding)
print(count_parameters(model)[1], 'numbers again, same as the base:', count_parameters(base)[1])
```

The same experiment for different ranks, 3 seeds each (`python -m models.example.lora_task`). Training on **only the new words**:

| | trainable numbers | new fruits written right | loss on the 20 old fruits |
|---|---|---|---|
| before | | 0% | 0.15 |
| full fine-tuning | 31,456 | 100% | 2.57 |
| LoRA $r=1$ | 1,024 | 23% | 1.96 |
| LoRA $r=2$ | 2,048 | 53% | 2.42 |
| LoRA $r=4$ | 4,096 | 83% | 2.48 |
| LoRA $r=8$ | 8,192 | **100%** | 2.73 |

Two lessons. First, **the rank is the capacity**: the more new things to learn, the bigger $r$ must be, and $r = 8$ (a quarter of the numbers) is already as good as full fine-tuning here.
Second, **everything forgot the old fruits**, LoRA included (loss 0.15 → 2+). Freezing $W$ does not protect against forgetting when the correction is free to change the output.
The cure is the same as for full fine-tuning: **mix old and new data**. With the new words mixed with the old ones, the old-fruit loss stays at 0.22–0.28 for every method (while LoRA learns the new words more slowly, 63% at $r=8$ in 300 steps).

## Check yourself

1. Why initialise $B$ with zeros and $A$ random, and not both random?

<details><summary>Answer</summary>

We want $BA = 0$ at the start, so the model is *exactly* the pretrained one. With $B = 0$ the gradient for $B$ is still non-zero (it depends on $A$), so $B$ starts learning at step one, and then $A$ gets gradients too. If both were zero, neither could ever move.
</details>

2. Compared with full fine-tuning, what is cheaper and what is not?

<details><summary>Answer</summary>

Cheaper: gradients and optimizer states exist only for $A$ and $B$ (memory), and each task needs only a tiny adapter file. Not cheaper: the forward and backward passes still run through the full $W$, so compute per step is similar.
</details>

<details><summary>Going deeper</summary>

- **Which matrices?** The paper adapted only the attention matrices; later work (and our code) adapts all linear layers, which usually works better at the same total rank.
- **QLoRA** keeps the frozen $W$ in 4-bit numbers and trains $A, B$ in 16-bit, which fits a 65B-parameter model on one GPU.
- **rsLoRA** uses $\alpha / \sqrt{r}$ instead of $\alpha / r$, which keeps the update size stable at large $r$.
- **How much does it change?** The change a full fine-tune makes to a matrix is often *not* exactly low-rank; LoRA works because the task needs only a few directions.
</details>

---
[Course map](../../README.md) · Prev: [I19 · Packing and batch arithmetic](19_packing_and_batches.md) · Next: [I21 · Text embeddings and pooling](21_text_embeddings.md)
