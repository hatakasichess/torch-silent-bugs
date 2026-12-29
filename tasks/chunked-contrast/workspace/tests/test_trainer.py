import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from contrast import contrast
from encoder import Encoder
from trainer import Trainer


def test_vectors_have_length_one():
    vectors = Encoder().eval()(torch.randint(0, 200, (3, 5)))
    assert torch.allclose(vectors.norm(dim=1), torch.ones(3))


def test_copies_are_not_wrong_answers():
    vectors = torch.eye(3)
    alone = contrast(vectors[:2], vectors[:2], torch.tensor([0, 1]), torch.tensor(0.0))
    again = contrast(vectors[[0, 0]], vectors[[0, 0]], torch.tensor([0, 0]), torch.tensor(0.0))
    assert alone > 0 and again == 0


def test_step_makes_the_loss_smaller():
    torch.manual_seed(0)
    trainer = Trainer(Encoder(dropout=0.0), chunk=4)
    batch = torch.randint(0, 200, (8, 5)), torch.randint(0, 200, (8, 5)), torch.arange(8)
    losses = [trainer.step(*batch) for _ in range(20)]
    assert losses[-1] < losses[0]
