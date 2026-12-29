import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from model import TextClassifier
from optimizer import Config, learning_rate, make_optimizer
from train import make_texts, train


def test_warmup():
    config = Config(lr=0.1, warmup=4)
    assert [round(learning_rate(step, config), 4) for step in range(6)] == [0.025, 0.05, 0.075, 0.1, 0.1, 0.1]


def test_every_parameter_is_trained():
    model = TextClassifier()
    optimizer = make_optimizer(model, Config())
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(list(model.parameters()))


def test_learns():
    torch.manual_seed(0)
    history = train(TextClassifier(), *make_texts(), Config(steps=100))
    assert history[-1] < 0.5 * history[0]
