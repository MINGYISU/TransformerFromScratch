# I12 · Subword tokenizers (BPE)

**Track: 🟡 Intermediate**

> In one sentence: byte-pair encoding (BPE) builds a vocabulary by starting from single characters and repeatedly **merging the
> most frequent neighbouring pair** into one new token, so common chunks (`est`, `ing`, `the`) become single tokens and rare words
> are still spelled out of smaller pieces.

## The idea

Our tokenizer ([B10](../1_basic/10_tokenizer.md)) uses one token per character. That is simple and never meets an unknown word, but the sequences are long:
`bananas` is 7 tokens, and attention cost grows with the **square** of the length. The opposite choice, one token per *word*, makes short
sequences but needs a huge vocabulary, and any new word (`bananarama`) is unknown.

**Subword** tokenizers sit in between, and BPE (Sennrich et al., 2016; used by GPT-2, GPT-4, Llama) is the classic recipe. Training it is a loop:

1. Start with every word split into single characters.
2. Count every pair of neighbouring symbols, over the whole text.
3. **Merge** the most frequent pair into a new symbol, everywhere.
4. Repeat for a chosen number of merges.

The list of merges *is* the tokenizer. To tokenize a new word, split it into characters and apply the merges **in the order they were learned**.
The vocabulary size is then (characters + number of merges): you pick it.

## By hand

The classic example: the text has `low` 5 times, `lower` 2 times, `newest` 6 times, `widest` 3 times.

| step | most frequent pair (count) | new token | e.g. `newest` is now |
|---|---|---|---|
| 0 | | | n e w e s t |
| 1 | e s (6 + 3 = 9) | `es` | n e w es t |
| 2 | es t (9) | `est` | n e w est |
| 3 | l o (5 + 2 = 7) | `lo` | n e w est |
| 4 | lo w (7) | `low` | n e w est |

Steps 1 and 2 tie with `s t` at 9; we take the pair seen first. Now try an **unseen** word, `lowest`: split into `l o w e s t`, apply the merges
in order: `es`, `est`, `lo`, `low` give `low` + `est`. Two pieces we know, and no unknown word.

## Code

[`models/example/bpe.py`](../../models/example/bpe.py), the core:

```python
from collections import Counter

def pair_counts(words):                      # words: {('l','o','w'): 5, ...}
    counts = Counter()
    for symbols, freq in words.items():
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += freq             # a pair counts once per occurrence of its word
    return counts

def merge_pair(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1]); i += 2      # glue the two symbols together
        else:
            out.append(symbols[i]); i += 1
    return tuple(out)

def train_bpe(text, num_merges):
    words = {tuple(w): f for w, f in Counter(text.split()).items()}
    merges = []
    for _ in range(num_merges):
        counts = pair_counts(words)
        best = counts.most_common(1)[0][0]
        merges.append(best)
        words = {merge_pair(s, best): f for s, f in words.items()}
    return merges
```

## Try it

```python
from models.example.bpe import train_bpe, BPETokenizer

text = 'low ' * 5 + 'lower ' * 2 + 'newest ' * 6 + 'widest ' * 3
print(train_bpe(text, 7))                      # [('e','s'), ('es','t'), ('l','o'), ('lo','w'), ('n','e'), ('ne','w'), ('new','est')]

tokenizer = BPETokenizer.train(text, num_merges=10)
print(tokenizer.split('lowest'))               # ['low', 'est']: a word it never saw
print(tokenizer.encode('low newest'))          # token ids
```

Now our fruit names. More merges give a bigger vocabulary but **shorter** sequences:

```python
from models.example.train import FRUITS

fruit_text = ' '.join(FRUITS)
for merges in (0, 10, 20, 40):
    tok = BPETokenizer.train(fruit_text, merges)
    n_tokens = sum(len(tok.split(word)) for word in FRUITS)
    print(f'{merges:2d} merges: vocabulary {tok.vocab_size():2d}, the 20 fruit names need {n_tokens} tokens')
```

| merges | vocabulary | tokens for the 20 fruit names |
|---|---|---|
| 0 (characters) | 22 | 100 |
| 10 | 32 | 75 |
| 20 | 42 | 63 |
| 40 | 62 | 43 |

This is the trade-off in one table: a larger vocabulary means a bigger embedding table ([B11](../1_basic/11_token_embeddings.md), $V \times E$ numbers) and a larger output layer, but shorter sequences, so cheaper attention and more text in the same context window.

## Check yourself

1. With 0 merges, what does BPE give you? With infinitely many?

<details><summary>Answer</summary>

0 merges: our character tokenizer. Many merges: every word seen in training becomes a single token (a word tokenizer), but unseen words can still be spelled with smaller pieces.
</details>

2. Why must merges be applied in the order they were learned?

<details><summary>Answer</summary>

Later merges are built on earlier ones (`es` before `est`). Applying them in another order would give different pieces from the ones the model was trained on.
</details>

<details><summary>Going deeper: bytes, and real vocabularies</summary>

- **Byte-level BPE** (GPT-2): start from the 256 possible *bytes* instead of characters. Any text in any language or emoji can then be spelled, so there is never an unknown token.
- Real vocabularies: GPT-2 has about 50,000 tokens, Llama 3 about 128,000. Larger vocabularies also help other languages, whose words get cut into too many small pieces by an English-trained tokenizer.
- Real tokenizers first split text into words (and treat the space as part of the next word), so merges don't cross word boundaries. We split on spaces, too.
- Why does the rest of this course keep characters? Our words are short, and a character vocabulary of 87 keeps every example small enough to follow by hand.
</details>

---
[Course map](../../README.md) · Prev: [I11 · Sampling strategies: greedy, top-k, top-p](11_sampling_strategies.md) · Next: [I13 · The KV cache](13_kv_cache.md)
