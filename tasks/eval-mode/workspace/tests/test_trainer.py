import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from model import Classifier
from run import make_data
from trainer import Config, Trainer


def test_history():
    torch.manual_seed(0)
    history = Trainer(Classifier(), Config(steps=20, eval_every=5)).fit(make_data(100, 1), make_data(50, 2))
    assert [step for step, _, _ in history] == [5, 10, 15, 20]


def test_learns():
    torch.manual_seed(0)
    trainer = Trainer(Classifier(), Config(steps=300, eval_every=0))
    trainer.fit(make_data(500, 1), make_data(50, 2))
    assert trainer.evaluate(make_data(500, 3))[1] > 0.5


def test_frozen_encoder_keeps_its_weights():
    torch.manual_seed(0)
    model = Classifier()
    before = model.encoder[0].weight.clone()
    Trainer(model, Config(steps=10, freeze_encoder=True)).fit(make_data(100, 1), make_data(50, 2))
    assert torch.equal(model.encoder[0].weight, before)
