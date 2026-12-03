"""Reasoning in miniature (lesson A15)."""
import random
from math import comb
import torch
from models.rl.reasoning import (make_problem, solution, correct_answer, final_digit, reward, pass_at_k, majority_vote,
                                 arithmetic_tokenizer, new_model, sft, accuracy, MOD)

def test_solutions_end_in_the_right_answer():
    rng = random.Random(0)
    for _ in range(200):
        prompt, digits = make_problem(rng)
        assert final_digit(prompt + solution(digits, thinking=True)) == correct_answer(prompt) == final_digit(prompt + solution(digits, thinking=False))

def test_a_thinking_solution_is_one_small_sum_per_step():
    assert solution([3, 4, 2, 4, 1], thinking=True) == '3+4=2,2+2=4,4+4=3,3+1=4'
    assert solution([3, 4, 2, 4, 1], thinking=False) == '4'

def test_reward_checks_only_the_last_digit():
    assert reward(['3+4+2+4+1=4', '3+4+2+4+1=3', '3+4+2+4+1=3+4=2,2+2=4,4+4=3,3+1=4', '3+4+2+4+1=', '3+4+2+4+1=4,']).tolist() == [1, 0, 1, 0, 0]

def test_tokenizer_has_digits_and_the_same_size_as_the_model():
    tok = arithmetic_tokenizer()
    assert tok.vocab_size() == 16 and tok.vocabulary['<EOS>'] == 86 < new_model(0).vocab_size     # the model keeps its 87 embedding rows
    ids, _ = tok.tokenize(['3+4=2'])
    assert tok.decode(ids.tolist()) == ['3+4=2']

def test_pass_at_k_matches_brute_force():
    # n=5 tries, 2 right. k=1: 2/5. k=2: 1 - C(3,2)/C(5,2)=0.7; k=4: any 4 of 5 contain a right one: 1
    assert abs(pass_at_k(5, 2, 1) - 0.4) < 1e-9 and abs(pass_at_k(5, 2, 2) - 0.7) < 1e-9 and pass_at_k(5, 2, 4) == 1.0
    assert pass_at_k(5, 0, 5) == 0.0 and pass_at_k(5, 5, 1) == 1.0
    rng = random.Random(1)
    n, c, k = 8, 3, 3
    trials = [rng.sample(range(n), k) for _ in range(20000)]
    assert abs(sum(any(i < c for i in t) for t in trials) / 20000 - pass_at_k(n, c, k)) < 0.02

def test_majority_vote_picks_the_most_common_final_digit():
    assert majority_vote(['a=3', 'a=1', 'a=3', 'a=2']) == 3 and majority_vote(['a=', 'b']) is None

def test_thinking_learns_where_direct_answers_do_not():
    torch.manual_seed(0)
    thinking, direct = new_model(0), new_model(0)
    sft(thinking, steps=1000, thinking=True)
    sft(direct, steps=1000, thinking=False)
    assert accuracy(thinking, n=100) > 0.9 and accuracy(direct, n=100) < 0.5          # chance is 1/5
