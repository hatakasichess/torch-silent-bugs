import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from loss import IGNORE, tag_loss
from model import Tagger
from trainer import Trainer


def test_loss_ignores_words_without_a_tag():
    scores = torch.randn(2, 3, 6)
    tags = torch.tensor([[1, 2, IGNORE], [0, IGNORE, IGNORE]])
    right = -scores.log_softmax(-1)[[0, 0, 1], [0, 1, 0], [1, 2, 0]].mean()
    assert torch.allclose(tag_loss(scores, tags), right)


def test_two_replicas_learn_the_same_as_one():
    torch.manual_seed(0)
    words, tags = torch.randint(0, 50, (8, 5)), torch.randint(0, 6, (8, 5))
    languages = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    trained = []
    for replicas in (1, 2):
        torch.manual_seed(1)
        trainer = Trainer(Tagger(), replicas, clip=100.0)
        for _ in range(5):
            trainer.step(words, languages, tags)
        trained.append(trainer.models[0].state_dict())
    for name, weight in trained[0].items():
        assert torch.allclose(weight, trained[1][name], atol=1e-4), name
