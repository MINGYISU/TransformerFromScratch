"""Byte-pair encoding (BPE), the tokenizer idea behind GPT-2 and most LLMs: start from single characters and
repeatedly merge the most frequent neighbouring pair into a new token. See lessons/2_intermediate/12_bpe_tokenizer.md.
"""
from collections import Counter

def pair_counts(words: dict) -> Counter:
    """words: {tuple of symbols: how often the word appears}. Count every neighbouring pair, weighted by word frequency."""
    counts = Counter()
    for symbols, freq in words.items():
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += freq
    return counts

def merge_pair(symbols: tuple, pair: tuple) -> tuple:
    """Replace every occurrence of `pair` in `symbols` by the single merged symbol."""
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)

def train_bpe(text: str, num_merges: int) -> list:
    """Learn `num_merges` merge rules from a text. Returns the rules, in the order they were learned."""
    words = {tuple(word): freq for word, freq in Counter(text.split()).items()}
    merges = []
    for _ in range(num_merges):
        counts = pair_counts(words)
        if not counts:
            break
        best = counts.most_common(1)[0][0]            # ties: the pair seen first wins
        merges.append(best)
        words = {merge_pair(symbols, best): freq for symbols, freq in words.items()}
    return merges

class BPETokenizer:
    def __init__(self, merges: list, base_chars: list):
        self.merges = merges
        # vocabulary: 0 = <unk>, then single characters, then one new token per merge
        tokens = ['<unk>'] + list(base_chars) + [a + b for a, b in merges]
        self.vocabulary = {token: i for i, token in enumerate(tokens)}

    @classmethod
    def train(cls, text: str, num_merges: int):
        return cls(train_bpe(text, num_merges), sorted(set(text) - {' ', '\n'}))

    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def split(self, word: str) -> list:
        """A word -> its tokens: apply the merge rules in the order they were learned."""
        symbols = tuple(word)
        for pair in self.merges:
            symbols = merge_pair(symbols, pair)
        return list(symbols)

    def encode(self, text: str) -> list:
        """Text -> token ids (words are encoded one by one; spaces are not tokens in this tiny version)."""
        return [self.vocabulary.get(token, 0) for word in text.split() for token in self.split(word)]

    def decode_word(self, ids: list) -> str:
        inverse = {i: t for t, i in self.vocabulary.items()}
        return ''.join(inverse[i] for i in ids)
