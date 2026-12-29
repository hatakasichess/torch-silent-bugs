import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from losses import gaussian_loss, weighted_error
from model import Regressor
from train import fit, make_data


def test_equal_weights_give_the_mean():
    mean, targets = torch.tensor([[1.0], [2.0], [4.0]]), torch.tensor([[1.5], [2.0], [3.0]])
    assert torch.isclose(weighted_error(mean, targets, torch.ones(3)), torch.tensor(0.5))
    loss = gaussian_loss(mean, torch.zeros(3, 1), targets, torch.ones(3))
    assert torch.isclose(loss, 0.5 * ((mean - targets) ** 2).mean())


def test_learns():
    torch.manual_seed(0)
    inputs, targets, _ = make_data(200)
    history = fit(Regressor(), inputs, targets, torch.ones(200), epochs=20)
    assert sum(history[-5:]) < sum(history[:5])
