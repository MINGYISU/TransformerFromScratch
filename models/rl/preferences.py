"""Captain Arr, our pretend human labeller (lessons A10-A12).

The captain is stocking his ship and wants fruit — and, being a pirate, he loves the letter 'r'.
He can't give a score from 1 to 10, but show him two words and he'll point at the one he likes better:
the one with more r's. When both have the same number of r's he just picks one at random.
"""
import random
import torch
from models.example.train import FRUITS
from models.rl.common import sample, FIRST_LETTERS

def captain_arr(word: str) -> int:
    """The hidden rule behind the captain's choices (the reward model never sees this function)."""
    return word.count('r')

def label_pair(word_a: str, word_b: str, rng: random.Random) -> tuple:
    """Show the captain two words; returns (chosen, rejected)."""
    a, b = captain_arr(word_a), captain_arr(word_b)
    if a > b or (a == b and rng.random() < 0.5):
        return word_a, word_b
    return word_b, word_a

def make_pairs(model, n_pairs: int=256, seed: int=0) -> list:
    """Let the model write two answers to the same one-letter prompt, and let the captain choose.
    Returns a list of (prompt, chosen, rejected). Pairs of identical words are skipped (nothing to choose).
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pairs = []
    while len(pairs) < n_pairs:
        prompts = [rng.choice(FIRST_LETTERS) for _ in range(64)]
        _, words_a = sample(model, prompts)
        _, words_b = sample(model, prompts)
        for prompt, a, b in zip(prompts, words_a, words_b):
            if a != b and len(pairs) < n_pairs:
                pairs.append((prompt, *label_pair(a, b, rng)))
    return pairs

def score(words: list) -> dict:
    """What we report for a batch of words: the captain's true score and how many are real fruit."""
    return {'r_per_word': sum(map(captain_arr, words)) / len(words),
            'real_fruit': sum(w in FRUITS for w in words) / len(words)}

def evaluate(model, samples_per_prompt: int=20, seed: int=1) -> dict:
    """Let the model write samples_per_prompt words for every first letter and score them."""
    torch.manual_seed(seed)
    _, words = sample(model, FIRST_LETTERS * samples_per_prompt)
    return {**score(words), 'words': words[:len(FIRST_LETTERS)]}
