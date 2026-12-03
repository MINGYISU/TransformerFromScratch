# A18 · Probing: what does a model know at each layer, and does it use it?

**Track: 🔴 Advanced**

> In one sentence: a **probe** is a small classifier trained to read a fact (the previous token, the part of speech, the answer) out of a model's hidden vectors; if it succeeds, the information is *there*.
> It does not show that the model *uses* it: for that you have to change the hidden vectors and see what breaks.

## Before we start: a quick recap

- **The residual stream** ([B15](../1_basic/15_the_transformer_block.md)): each layer adds to the vector of every position. The vector after layer $l$ is what layer $l+1$ gets to read.
- **Induction heads** ([A16](16_induction_heads.md)): there we found what a model does by *looking at attention* and by *switching heads off*. Probing is the other standard tool: look at the **vectors**.
- **The language of A17** ([scaling laws](17_scaling_laws.md)): a made-up language where each token depends on the **two** tokens before it, with a known table. We use it again because it tells us *what the model should know*: the current token and the one before it, and nothing earlier.
- **Linear and non-linear** ([B07](../1_basic/07_first_neural_network.md)): a linear map cannot compute XOR; a layer with a ReLU can.

## The idea

**Recipe.** (1) Run the model on text and save the hidden vector of every position after every layer. (2) Pick a fact about each position: "the token one step back", "the part of speech". (3) Train a small classifier, the probe, to predict the fact from the vector. (4) Test it on **new text**. Accuracy far above chance means the fact can be read from that layer.

**Three ways to be misled**, and what to do about each:

| trap | what it looks like | the fix |
|---|---|---|
| **The probe is too strong** | a big probe learns the fact *itself*, from almost nothing in the vector | compare with the same probe on an **untrained** model; start with a **linear** probe |
| **The probe is too weak** | a linear probe fails, yet the fact is there in a twisted shape | also try a small non-linear (MLP) probe, and say which one you used |
| **Present is not used** | the probe reads the fact, yet the model never needs it | **intervene**: remove what the probe found, and check the model's own loss |

*Why this matters.* Probing is how people found that models' middle layers hold grammar and word meaning before the last layers use them for prediction, and how researchers look for what a model "knows" before it says it. But a probe is a measuring instrument with its own opinions: the third trap is the one most often forgotten.

## By hand

Four tokens, each with a hidden vector of two numbers, and a fact we want to read: is it "A or B" ($0$) or "C or D" ($1$)?

| token | vector | fact |
|---|---|---|
| A | (0, 0) | 0 |
| B | (1, 0) | 0 |
| C | (0, 1) | 1 |
| D | (1, 1) | 1 |

The linear probe $\,\hat y = [\,x_2 > 0.5\,]$ gets all four right: the fact lies along one direction. Now change the fact to **XOR** of the two numbers: A: 0, B: 1, C: 1, D: 0. No line separates $\{A, D\}$ from $\{B, C\}$. The information is perfectly present, yet a linear probe sits at 50%, while a probe with one hidden ReLU layer gets 100%. A probe's score depends on its **shape** as much as on the vector.

## Code

[`models/example/probing.py`](../../models/example/probing.py).

- `hidden_states(model, ids)` returns the vectors at four moments: after the embedding, after block 1, after block 2, after the final norm. It accepts an `edit` function that changes the vectors in the middle and lets the rest of the model run (used for the intervention).
- `probe_data(model, source, layer, target)` builds the training set. Targets: `'back k'` (the token $k$ steps back, $k=0$ is the current token) and `'likeliest next'` (the most probable next token in the true table, which depends on the last two tokens *together*).
- `fit_probe` trains the probe on 80% of the sequences, and reports accuracy on the other 20%. `hidden=0` is a linear probe.
- `direction_removal` removes a set of directions from every vector (a projection), and `loss_with_edit` measures the model's loss afterwards.

```python
import torch
from models.example.scaling import Source, make_model
from models.example.probing import probe_data, fit_probe, direction_removal, loss_with_edit

torch.set_num_threads(1)
source = Source()
torch.manual_seed(0)
model = make_model(16)                                          # untrained: random weights

# the by-hand XOR example: a linear probe against one with a hidden layer
x = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
xor = torch.tensor([0, 1, 1, 0])
for hidden in (0, 8):
    probe = torch.nn.Sequential(torch.nn.Linear(2, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 2)) if hidden else torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(probe.parameters(), lr=0.05)
    for _ in range(500):
        loss = torch.nn.functional.cross_entropy(probe(x), xor)
        opt.zero_grad(); loss.backward(); opt.step()
    print('hidden', hidden, 'accuracy', (probe(x).argmax(-1) == xor).float().mean().item())

# a linear probe reads the CURRENT token straight from the embedding (the embedding IS the token)
feats, labels, n = probe_data(model, source, layer=0, target='back 0', n_seq=300)
print('current token, from the embedding: %.2f' % fit_probe(feats, labels, n, steps=200)[0])

# removing directions after block 1: removing nothing is the plain loss; removing 3 directions edits what block 2 sees
# (an untrained model barely cares: its loss is near ln 32 = 3.47 either way)
ids_loss = lambda remove: loss_with_edit(model, source, 1, remove, n=64)
print('loss: %.2f -> %.2f' % (ids_loss(lambda v: v), ids_loss(direction_removal(torch.randn(3, 16)))))
```

## Try it

```bash
python -m models.example.probing       # about 10 minutes (trains the model, then ~50 probes); results in probing_results.json
```

The model: 2 layers, 48 features, trained for 6000 steps on the language of A17. Its loss is 1.751; the floor is 1.678, so it has learned the table almost perfectly.

**A. What does a linear probe read at each layer?** Accuracy on new sequences (chance is $1/32 = 0.03$). Columns are: embedding, after block 1, after block 2, final norm. The *untrained* row is the same architecture with random weights.

| fact | model | embedding | block 1 | block 2 | final |
|---|---|---|---|---|---|
| the current token | trained | 1.00 | 1.00 | 1.00 | 1.00 |
| | untrained | 1.00 | 0.57 | 0.37 | 0.37 |
| the token 1 back | trained | 0.06 | 0.42 | **0.69** | 0.69 |
| | untrained | 0.06 | 0.11 | 0.10 | 0.11 |
| the token 2 back | trained | 0.06 | 0.09 | 0.10 | 0.10 |
| | untrained | 0.06 | 0.11 | 0.10 | 0.10 |
| the token 3 back | trained | 0.04 | 0.05 | 0.05 | 0.05 |
| | untrained | 0.04 | 0.11 | 0.10 | 0.10 |
| the likeliest next token | trained | 0.12 | 0.38 | **0.89** | 0.89 |
| | untrained | 0.12 | 0.08 | 0.07 | 0.06 |

What the table says:

- **The model keeps exactly what the language needs, and no more.** The next token depends on the current token and the one before. Both are readable (1.00 and 0.69); the tokens two and three back are not (0.10 and 0.05, **no better than the untrained model**). Nobody told the model this; the loss did.
- **Information about the previous token builds up with depth** (0.06 → 0.42 → 0.69): attention in the blocks copied it in. In the embedding it is absent, as it must be, since the embedding sees one token at a time.
- **The untrained row is the baseline.** Even a random model gets 0.10 on the tokens behind: random attention averages earlier tokens into the vector, leaving a trace. And an untrained model *loses* the current token layer by layer (1.00 → 0.37) as it is mixed with the rest. So the numbers to read are the differences from the untrained row.

**B. A weak probe can miss what is there.** "The likeliest next token" depends on two tokens together, like the XOR of the by-hand example. Linear against MLP probe (trained model):

| | embedding | block 1 | block 2 | final |
|---|---|---|---|---|
| linear | 0.12 | 0.38 | 0.89 | 0.89 |
| MLP (128 hidden) | 0.12 | **0.75** | 1.00 | 1.00 |

After block 1 the answer is *there* (MLP: 0.75) but twisted (linear: 0.38); only after block 2 is it laid out so that a linear map reads it (0.89), which is just what the output layer, a linear map, needs. Say "linearly decodable" when you mean it.

**C. Present is not used.** After block 2 the previous token is readable with 0.69, and "the likeliest next token" with 0.89. Do both matter to the model? We remove the $k$ strongest directions of each probe from every vector after block 2 and measure the *model's own* test loss (1.751 before):

| directions removed | loss without the **previous-token** probe's directions | loss without the **likeliest-next** probe's directions | loss without $k$ typical directions |
|---|---|---|---|
| 2 | 1.756 | 1.893 | 1.981 |
| 4 | 1.764 | 2.014 | 2.187 |
| 8 | 1.783 | 2.304 | 2.549 |
| 16 | 2.055 | 2.953 | 3.172 |

Removing the directions where the previous token is readable **hardly matters** (+0.013 at $k=4$), although it is readable at 0.69: by block 2 the model has already folded that information into what it needs ("what comes next") and the leftover copy is not read. Removing the directions of "likeliest next" **hurts** (+0.26 at $k=4$), because the output layer is reading them. The probe accuracy alone, 0.69 and 0.89, would not have told us the difference between 'present' and 'used' as sharply.

**A fair warning about this control.** "Typical directions" are directions the vectors really vary along, so they carry much of the signal, and removing them hurts **more** than either probe (1.98 at $k=2$). That makes them a crude yardstick, not a proof of anything: what the first two columns show is a *comparison between two facts*, not an absolute measure. Real work uses sturdier interventions (for example *activation patching*, where you swap a vector for the one from a different input), and still reads the result carefully.

## Exercises

1. A probe on layer 6 of some model predicts the part of speech with 95% accuracy. What two checks would you do before saying "layer 6 knows grammar"?

<details><summary>Answer</summary>

(1) Run the same probe on the **untrained** model (or on the embeddings only), since part of speech is largely a property of the word itself and 90% might be free; the claim is about the difference. (2) Check that the probe is not too strong (a large MLP can learn the task itself), for example by trying a linear probe, and ideally by training it on a *control* task with random labels per word to see how much the probe can memorise. Then, to say the model *uses* it, intervene.
</details>

2. Why can the probe for "the token 2 back" only reach 0.10 in the trained model, when the information was *in the input*?

<details><summary>Answer</summary>

The model is trained only to predict the next token, and in this language the token 2 back does not change the answer. Anything not needed for the loss gets no reason to survive in the vectors. What was readable at layer 0 in the *input* (position by position) is gone because nothing was trained to carry it. The vectors hold a task-shaped summary, not a recording of the input.
</details>

3. In C, removing 16 directions of the previous-token probe raises the loss from 1.751 to 2.055. Did that show the model *uses* the previous token, after all?

<details><summary>Answer</summary>

Not by itself. With 16 directions of a 48-dimensional space, we also remove a third of the whole vector, including directions that carry other things (the current token, the answer). That is why comparing with typical directions, and looking at small $k$, matters: at $k=2$ to $8$ the previous-token directions are nearly free to remove, which is the informative part of the table.
</details>

<details><summary>Going deeper</summary>

- **Hewitt and Liang (2019), "Designing and interpreting probes with control tasks"** introduced the random-label *control* and the idea of **selectivity**: probe accuracy on the real task minus probe accuracy on a control where the labels are a random function of the word. A high-capacity probe can get a high score by memorising.
- **Causal methods:** *activation patching* (copy a vector from one run into another and see which prediction follows), *causal tracing* (Meng et al., 2022: where does a model store a fact?), and *amnesic probing* (Elazar et al., 2021: remove the information a probe uses, as here, and see what breaks).
- **Sparse autoencoders** (Anthropic, Bricken et al., 2023): instead of asking "is this fact here?", learn a large dictionary of directions from the vectors themselves, and read what each one means.
- **Where to go from here:** this is the last planned lesson. The [course map](../../README.md) lists all of them.
</details>

---
[Course map](../../README.md) · Prev: [A17 · Scaling laws: how loss falls with model size, data and compute](17_scaling_laws.md)
