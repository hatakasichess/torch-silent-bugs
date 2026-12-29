import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from run import new_trainer


def test_learns():
    history = new_trainer().train(200)
    assert sum(history[-20:]) < 0.7 * sum(history[:20])


def test_load_restores_weights_and_step(tmp_path):
    first = new_trainer()
    first.train(7)
    first.save(tmp_path / "checkpoint.pt")
    second = new_trainer()
    second.load(tmp_path / "checkpoint.pt")
    assert second.step == 7
    for a, b in zip(first.model.parameters(), second.model.parameters()):
        assert torch.equal(a, b)
