"""Scaling laws in miniature (lesson A17)."""
import math
import torch
from models.example.scaling import Source, make_model, count_parameters, sequence_loss, fit_power_law, train, heldout_loss, VOCAB

def test_every_context_allows_only_a_few_next_tokens():
    source = Source(choices=6)
    assert torch.allclose(source.table.sum(1), torch.ones(VOCAB * VOCAB), atol=1e-5)
    assert ((source.table > 0).sum(1) == 6).all()

def test_entropy_is_what_the_true_model_scores_on_sampled_text():
    """The best possible loss: the average -log p of the true table on text from the source must agree with source.entropy()."""
    source = Source()
    ids = source.sample(2000, generator=torch.Generator().manual_seed(0))
    ctx = ids[:, :-2] * VOCAB + ids[:, 1:-1]
    nll = -torch.log(source.table[ctx, ids[:, 2:]]).mean().item()
    assert abs(nll - source.entropy()) < 0.02
    assert 0 < source.entropy() < math.log(6)                    # below the 'six equally likely choices' bound

def test_samples_obey_the_table():
    source = Source()
    ids = source.sample(50, generator=torch.Generator().manual_seed(1))
    ctx = ids[:, :-2] * VOCAB + ids[:, 1:-1]
    assert (source.table[ctx, ids[:, 2:]] > 0).all()              # never a token the table forbids

def test_power_law_fit_recovers_the_exponent():
    sizes = [1e3, 1e4, 1e5, 1e6]
    A, alpha = fit_power_law(sizes, [2.0 * n ** -0.3 for n in sizes])
    assert abs(A - 2.0) < 1e-6 and abs(alpha - 0.3) < 1e-9

def test_wider_models_have_more_parameters_and_the_right_output_size():
    small, big = make_model(8), make_model(16)
    assert count_parameters(big) > count_parameters(small)
    assert small(torch.zeros(2, 5, dtype=torch.long)).shape == (2, 5, VOCAB)

def test_sequence_loss_matches_cross_entropy_on_positions_with_two_tokens_of_context():
    torch.manual_seed(0)
    model, ids = make_model(8), Source().sample(3, generator=torch.Generator().manual_seed(2))
    logits = model(ids[:, :-1])[:, 1:]
    ref = torch.nn.functional.cross_entropy(logits.reshape(-1, VOCAB), ids[:, 2:].reshape(-1))
    assert torch.allclose(sequence_loss(model, ids), ref, atol=1e-5)

def test_untrained_model_scores_about_uniform_guessing_and_training_helps():
    torch.manual_seed(0)
    source, model = Source(), make_model(16)
    before = heldout_loss(model, source, n=64)
    assert abs(before - math.log(VOCAB)) < 0.3
    train(model, source, steps=60, eval_every=60)
    assert heldout_loss(model, source, n=64) < before

def test_a_fixed_dataset_is_all_the_model_sees():
    """With a one-sequence dataset the model can memorise it: train loss drops far below the test loss."""
    torch.manual_seed(0)
    source, model = Source(), make_model(16)
    data = source.sample(1, generator=torch.Generator().manual_seed(3))
    train(model, source, steps=150, dataset=data, eval_every=150)
    with torch.no_grad():
        assert sequence_loss(model, data).item() < heldout_loss(model, source, n=64) - 0.5
