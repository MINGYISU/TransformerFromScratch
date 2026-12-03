"""DPO variants (lesson A14)."""
import torch
from modules.rl import dpo_loss, ipo_loss, dpo_nll_loss, simpo_loss, preference_margin

Z = torch.zeros(1)

def test_dpo_and_ipo_at_the_start_and_at_their_goals():
    assert torch.allclose(dpo_loss(Z, Z, Z, Z, beta=0.5), torch.tensor(0.6931), atol=1e-4)
    assert torch.allclose(ipo_loss(Z, Z, Z, Z, beta=0.5), torch.tensor(1.0))                # margin 0, target 1/(2*0.5)=1
    reached = ipo_loss(torch.tensor([0.5]), torch.tensor([-0.5]), Z, Z, beta=0.5)             # margin 1 = the target
    assert reached < 1e-9

def test_dpo_keeps_pushing_but_ipo_stops():
    """Moving the margin from the target 1 to 5: IPO's loss GROWS again (it overshoots), DPO's keeps shrinking."""
    m = lambda margin: (torch.tensor([margin]), Z, Z, Z)
    assert dpo_loss(*m(5.0), beta=0.5) < dpo_loss(*m(1.0), beta=0.5)
    assert ipo_loss(*m(5.0), beta=0.5) > ipo_loss(*m(1.0), beta=0.5)

def test_margin_is_a_difference_of_gains():
    assert preference_margin(torch.tensor([-1.0]), torch.tensor([-5.0]), torch.tensor([-2.0]), torch.tensor([-3.0])).item() == 1 - (-2)

def test_nll_term_rewards_a_likelier_chosen_answer_at_equal_margin():
    """Two policies with the same margin: the one that keeps the chosen answer likely has the lower loss with the NLL term (and equal DPO loss)."""
    ref = torch.tensor([-4.0])
    a = (torch.tensor([-4.0]), torch.tensor([-6.0]))          # chosen unchanged, rejected pushed down 2
    b = (torch.tensor([-7.0]), torch.tensor([-9.0]))          # chosen down 3, rejected down 5: also a margin of 2
    assert torch.allclose(dpo_loss(*a, ref, ref, beta=0.5), dpo_loss(*b, ref, ref, beta=0.5))
    assert dpo_nll_loss(*a, ref, ref, beta=0.5) < dpo_nll_loss(*b, ref, ref, beta=0.5)

def test_simpo_uses_average_log_probability_so_length_does_not_matter():
    short = simpo_loss(torch.tensor([-2.0]), torch.tensor([-4.0]), torch.tensor([2.0]), torch.tensor([2.0]))
    long = simpo_loss(torch.tensor([-4.0]), torch.tensor([-8.0]), torch.tensor([4.0]), torch.tensor([4.0]))
    assert torch.allclose(short, long)
