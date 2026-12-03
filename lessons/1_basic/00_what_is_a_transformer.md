# B00 · What is a transformer?

**Track: 🟢 Basic**

> In one sentence: a large language model (LLM) is a machine that reads some text and
> **guesses the next piece of text** — and a *transformer* is the design of that machine.

No code in this lesson. Just the big picture we'll build, piece by piece, in the rest of the course.

## 1. An LLM does one thing: guess what comes next

Give it `ban`. It doesn't "know" the word banana. It looks at what it has read so far and
gives a **probability for every possible next piece**:

![probability of each next token](../figures/00_next_token.png)

It picks one (here, probably `a`), sticks it on the end, and asks itself again:

```
ban      → a
bana     → n
banan    → a
banana   → <end>
```

That's it. Chat assistants, code assistants, translators — all of them are this loop,
repeated very fast, with a very big model.

## 2. What happens inside

```mermaid
flowchart LR
    A["text<br/>'ban'"] --> B["tokens<br/>[2, 1, 14]"]
    B --> C["vectors<br/>one list of numbers per token"]
    C --> D["transformer block<br/>× N"]
    D --> E["a score for every<br/>possible next token"]
    E --> F["probabilities"]
    F --> G["pick next token<br/>'a'"]
    G -. "add it to the text, repeat" .-> A
```

1. **Tokens** — computers only understand numbers, so we cut text into small pieces and give each piece an id.
2. **Vectors** — each id becomes a list of numbers that describes the token (and its position).
3. **Transformer blocks** — the real work. Each block has two steps:
   - **Attention: tokens talk to each other.** Each token looks at the tokens before it
     and collects what is useful. In `ban`, the `n` might look back at the `b`.
   - **Feed-forward: each token thinks alone.** Each token digests what it collected.

   Stack the block many times, and the understanding gets deeper with every layer.
4. **Scores → probabilities** — compare the final vector to every token in the vocabulary
   and turn those scores into probabilities.

## 3. How does it learn?

At the start, all the numbers inside the model are random, so its guesses are random.
We teach it by showing it lots of text and repeating:

```mermaid
flowchart LR
    A["guess the next token"] --> B["measure how wrong<br/>(the loss)"]
    B --> C["find which way to adjust<br/>each number (gradients)"]
    C --> D["adjust a tiny bit<br/>(gradient descent)"]
    D --> A
```

After many rounds the guesses get good. Nobody writes rules like "after `bana` comes `n`" —
the model discovers them by itself, just from being corrected.

## 4. Where each piece is taught

| Piece | Lessons |
|---|---|
| The math tools: numbers in grids, slopes, loss, walking downhill | B01–B04 |
| Simple neural networks | B05–B07 |
| Turning scores into probabilities and measuring "how wrong" | B08–B09 |
| Text → tokens → vectors | B10–B12 |
| Attention and the transformer block | B13–B15 |
| The full GPT: building it, training it and generating text | B16–B18 |

This basic track tells the whole story and stops there. Each lesson ends with a *Go further* pointer: the
[intermediate track](../2_intermediate/) (for readers who know some deep learning) goes deeper into training and into
how real LLMs are built and adapted, and the [advanced track](../3_advanced/) (for readers who want to do research) covers the
mathematics of post-training and the newest ideas.

## Check yourself

1. An LLM writes a 100-token answer. How many times did it run the "guess the next token" step?

<details><summary>Answer</summary>

100 times — once per token. That's why long answers take longer.
</details>

<details><summary>Going deeper: why the name "transformer"?</summary>

It comes from the 2017 paper *Attention Is All You Need*, which designed it for translation:
*transforming* a sentence in one language into another. GPT ("Generative Pre-trained Transformer")
keeps only the part that generates text, one token at a time. Before transformers, language
models read text one word after another (RNNs). Attention lets every token look at every earlier token
at once, which trains much faster on modern hardware.
</details>

---
[Course map](../../README.md) · Next: [B01 · Tensors](01_tensors.md)
