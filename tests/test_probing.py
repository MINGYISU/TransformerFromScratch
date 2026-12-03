"""Probing (lesson A18)."""
import torch
from models.example.scaling import Source, make_model, VOCAB
from models.example.probing import hidden_states, probe_data, fit_probe, direction_removal, loss_with_edit, LAYER_NAMES

torch.set_num_threads(1)

def test_hidden_states_end_in_the_models_own_logits():
    torch.manual_seed(0)
    model, ids = make_model(16), Source().sample(3, generator=torch.Generator().manual_seed(0))
    states, logits = hidden_states(model, ids)
    assert len(states) == len(LAYER_NAMES) == 4
    assert torch.allclose(logits, model(ids), atol=1e-5)

def test_a_residual_block_only_adds():
    torch.manual_seed(0)
    model, ids = make_model(16), Source().sample(2, generator=torch.Generator().manual_seed(1))
    states, _ = hidden_states(model, ids)
    assert torch.allclose(states[0], model.encode(ids))
    assert not torch.allclose(states[0], states[1])

def test_probe_labels_are_the_tokens_they_claim_to_be():
    torch.manual_seed(0)
    model = make_model(8)
    feats, labels, n = probe_data(model, Source(), layer=0, target='back 1', n_seq=5, first_position=4)
    ids = Source().sample(5, generator=torch.Generator().manual_seed(7))
    assert n == 5 and feats.shape == (5 * 28, 8)
    assert torch.equal(labels.reshape(5, 28), ids[:, 3:31])                  # the token one step before positions 4..31

def test_likeliest_next_label_follows_the_true_table():
    source = Source()
    _, labels, _ = probe_data(make_model(8), source, layer=0, target='likeliest next', n_seq=4)
    ids = source.sample(4, generator=torch.Generator().manual_seed(7))
    a, b = ids[0, 3].item(), ids[0, 4].item()
    assert labels[0].item() == source.table[a * VOCAB + b].argmax().item()

def test_a_linear_probe_reads_the_current_token_from_the_embedding():
    torch.manual_seed(0)
    feats, labels, n = probe_data(make_model(16), Source(), layer=0, target='back 0', n_seq=300)
    accuracy, _, _ = fit_probe(feats, labels, n, steps=200)
    assert accuracy > 0.95                                                     # the embedding IS the token

def test_a_probe_cannot_beat_chance_on_random_labels():
    torch.manual_seed(0)
    feats, _, n = probe_data(make_model(16), Source(), layer=1, target='back 0', n_seq=300)
    random_labels = torch.randint(VOCAB, (len(feats),), generator=torch.Generator().manual_seed(0))
    accuracy, _, _ = fit_probe(feats, random_labels, n, steps=100)
    assert accuracy < 0.12                                                     # chance is 1/32

def test_direction_removal_is_a_projection():
    torch.manual_seed(0)
    d = torch.randn(3, 10)
    remove = direction_removal(d)
    x = torch.randn(5, 10)
    y = remove(x)
    assert torch.allclose(y @ d.t(), torch.zeros(5, 3), atol=1e-5)             # nothing left along the removed directions
    assert torch.allclose(remove(y), y, atol=1e-5)                             # removing twice changes nothing

def test_removing_nothing_leaves_the_loss_and_removing_everything_changes_it():
    torch.manual_seed(0)
    model, source = make_model(16), Source()
    base = loss_with_edit(model, source, 1, lambda x: x, n=32)
    assert base == loss_with_edit(model, source, 1, lambda x: x, n=32)
    assert abs(loss_with_edit(model, source, 1, lambda x: x * 0, n=32) - base) > 1e-3
