"""Induction heads (lesson A16)."""
import random
import torch
from models.example.induction import make_batch, InductionModel, next_token_losses, half_losses, head_scores, ablation_losses, train

def test_batch_is_a_random_sequence_repeated():
    ids = make_batch(5, random.Random(0), vocab=24, half=7)
    assert ids.shape == (5, 14) and torch.equal(ids[:, :7], ids[:, 7:]) and ids.max() < 24

def test_losses_match_cross_entropy():
    torch.manual_seed(0)
    model, ids = InductionModel(), make_batch(3, random.Random(1))
    ref = torch.nn.functional.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:], reduction='none')
    assert torch.allclose(next_token_losses(model, ids), ref, atol=1e-5)

def test_untrained_model_guesses_about_ln_vocab():
    torch.manual_seed(0)
    first, second = half_losses(InductionModel(), make_batch(64, random.Random(2), half=9), half=9)
    assert 2.9 < first < 4.0 and 2.9 < second < 4.0       # ln 24 = 3.18, plus a little for the random starting weights

def test_attention_is_causal_and_rows_sum_to_one():
    torch.manual_seed(0)
    model, ids = InductionModel(), make_batch(2, random.Random(3), half=6)
    model(ids)
    for head in model._all_heads():
        p = head.pattern
        assert torch.allclose(p.sum(-1), torch.ones(2, 12), atol=1e-5)
        assert torch.equal(p.triu(1), torch.zeros_like(p))          # nothing above the diagonal: no peeking at the future

def test_the_future_cannot_change_an_earlier_prediction():
    torch.manual_seed(0)
    model, ids = InductionModel(), make_batch(2, random.Random(4), half=6)
    other = ids.clone(); other[:, 8:] = (other[:, 8:] + 1) % 24
    assert torch.allclose(model(ids)[:, :8], model(other)[:, :8], atol=1e-5)

def test_rope_model_ignores_position_vectors_but_the_absolute_one_does_not():
    torch.manual_seed(0)
    ids = make_batch(2, random.Random(5), half=6)
    rope, absolute = InductionModel(use_rope=True), InductionModel(use_rope=False)
    before = rope(ids), absolute(ids)
    rope.pos.data += 1; absolute.pos.data += 1
    assert torch.allclose(before[0], rope(ids)) and not torch.allclose(before[1], absolute(ids), atol=1e-3)

def test_ablating_a_head_changes_the_output_and_switching_it_back_restores_it():
    torch.manual_seed(0)
    model, ids = InductionModel(), make_batch(2, random.Random(6), half=6)
    base = model(ids)
    heads = model._all_heads()
    heads[0].ablate = True
    assert not torch.allclose(base, model(ids), atol=1e-4)
    heads[0].ablate = False
    assert torch.allclose(base, model(ids))
    assert set(ablation_losses(model, make_batch(8, random.Random(7), half=9))) == {'none', 'head 0', 'head 1', 'head 2', 'head 3'}

def test_head_scores_find_a_planted_pattern():
    """If a head attends exactly to the position after the earlier copy, its induction score is 1 and its previous-token score 0."""
    class Fixed:
        def __init__(self, T, half):
            self.pattern = torch.zeros(1, T, T)
            for t in range(T):
                self.pattern[0, t, max(t - half + 1, 0) if t >= half else 0] = 1
    class Stub:
        def __init__(self): self.head = Fixed(12, 6)
        def __call__(self, ids): return None
        def _all_heads(self): return [self.head]
    s = head_scores(Stub(), torch.zeros(1, 12, dtype=torch.long), half=6)[0]
    assert s['induction'] == 1.0 and s['previous-token'] == 0.0

def test_training_lowers_the_loss():
    torch.manual_seed(0)
    model = InductionModel()
    history = train(model, steps=60, log_every=30)['losses']
    assert sum(history[-10:]) < sum(history[:10])
