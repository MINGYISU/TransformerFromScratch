"""Reinforcement-learning formulas (modules/rl.py) vs hand calculations and PyTorch, plus small
end-to-end checks that each method actually learns."""
import math
import torch
import torch.nn.functional as F
from modules.function import log_sigmoid
from modules.rl import (discounted_returns, token_log_probs, reinforce_loss, group_advantages, ppo_clip_loss,
                        kl_divergence, bradley_terry_loss, dpo_loss)
from models.rl.bandit import Bandit, reinforce_bandit, epsilon_greedy
from models.rl.common import load_model, sequence_log_probs

torch.manual_seed(0)

def test_log_sigmoid_matches_torch_and_is_stable():
    x = torch.tensor([-1000., -5., 0., 5., 1000.])
    assert torch.allclose(log_sigmoid(x), F.logsigmoid(x))

def test_discounted_returns_by_hand():
    rewards = torch.tensor([0., 0., 1.])
    assert torch.allclose(discounted_returns(rewards, gamma=1.0), torch.tensor([1., 1., 1.]))
    assert torch.allclose(discounted_returns(rewards, gamma=0.5), torch.tensor([0.25, 0.5, 1.]))

def test_token_log_probs_matches_cross_entropy():
    logits, targets = torch.randn(4, 6, 10), torch.randint(0, 10, (4, 6))
    expected = -F.cross_entropy(logits.reshape(-1, 10), targets.reshape(-1), reduction='none').view(4, 6)
    assert torch.allclose(token_log_probs(logits, targets), expected, atol=1e-6)

def test_reinforce_loss_is_advantage_weighted_cross_entropy():
    logits, actions, advantages = torch.randn(5, 3), torch.tensor([0, 2, 1, 1, 0]), torch.randn(5)
    expected = (advantages * F.cross_entropy(logits, actions, reduction='none')).mean()
    assert torch.allclose(reinforce_loss(token_log_probs(logits, actions), advantages), expected, atol=1e-6)

def test_group_advantages_by_hand():
    adv = group_advantages(torch.tensor([[1., 0., 0., 1.], [1., 1., 1., 1.]]))
    assert torch.allclose(adv[0], torch.tensor([1., -1., -1., 1.]) * math.sqrt(3) / 2, atol=1e-4)
    assert torch.allclose(adv[1], torch.zeros(4))   # everyone equally good: nothing to learn

def test_ppo_clip_limits_the_ratio():
    old = torch.log(torch.tensor([0.5, 0.5]))
    new = torch.log(torch.tensor([1.0, 0.25]))      # ratios 2.0 and 0.5
    # positive advantage: the gain stops at ratio 1.2; negative advantage: stops at 0.8
    assert torch.allclose(ppo_clip_loss(new, old, torch.tensor([1., -1.])), torch.tensor(-(1.2 - 0.8) / 2))

def test_kl_divergence_matches_torch():
    p, q = torch.randn(3, 7), torch.randn(3, 7)
    expected = F.kl_div(F.log_softmax(q, -1), F.log_softmax(p, -1), log_target=True, reduction='none').sum(-1)
    assert torch.allclose(kl_divergence(p, q), expected, atol=1e-6)
    assert torch.allclose(kl_divergence(p, p), torch.zeros(3), atol=1e-6)

def test_bradley_terry_by_hand():
    # equal scores: the model is 50/50, loss = -log 0.5
    assert math.isclose(bradley_terry_loss(torch.tensor([2.]), torch.tensor([2.])).item(), math.log(2), rel_tol=1e-6)
    assert bradley_terry_loss(torch.tensor([5.]), torch.tensor([0.])) < bradley_terry_loss(torch.tensor([0.]), torch.tensor([5.]))

def test_dpo_loss_is_bradley_terry_on_log_ratios():
    lp_c, lp_r, ref_c, ref_r = torch.randn(4, 4).unbind(0)
    expected = -F.logsigmoid(0.1 * ((lp_c - ref_c) - (lp_r - ref_r))).mean()
    assert torch.allclose(dpo_loss(lp_c, lp_r, ref_c, ref_r, beta=0.1), expected, atol=1e-6)
    # before any training (policy = reference) the loss is log 2
    assert math.isclose(dpo_loss(lp_c, lp_r, lp_c, lp_r).item(), math.log(2), rel_tol=1e-6)

def test_epsilon_greedy_finds_the_best_machine():
    explore = epsilon_greedy(Bandit(seed=0), steps=500, epsilon=0.1, seed=0)
    assert max(range(3), key=lambda a: explore['counts'][a]) == 2

def test_reinforce_learns_the_best_machine():
    probs = reinforce_bandit(Bandit(seed=0), steps=300, lr=0.3, seed=0)['probs'][-1]
    assert probs[2] > 0.8

def test_sequence_log_probs_skips_prompt_and_padding():
    model = load_model()
    ids, _ = model.tokenizer.tokenize(['fig', 'banana'])        # 'fig<EOS>' is padded with 0s
    with torch.no_grad():
        log_p = torch.log_softmax(model(ids[:1, :3]), dim=-1)[0]   # predictions after 'f', 'fi', 'fig'
        by_hand = sum(log_p[t, ids[0, t + 1]] for t in range(3))  # p(i | f) p(g | fi) p(<EOS> | fig)
        assert torch.allclose(sequence_log_probs(model, ids, prompt_len=1)[0], by_hand, atol=1e-5)
