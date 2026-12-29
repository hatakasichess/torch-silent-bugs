import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import PAD_TAG, make_sentences, pad_batch
from model import Tagger
from train import TrainConfig, train


def test_padding():
    words, tags = pad_batch(make_sentences(4, seed=3))
    assert words.shape == tags.shape
    assert ((words == 0) == (tags == PAD_TAG)).all()


def test_loss_goes_down():
    torch.manual_seed(0)
    history = train(Tagger(), make_sentences(200, seed=1), TrainConfig(batch_size=20, epochs=8))
    assert sum(history[-5:]) < 0.8 * sum(history[:5])


def test_number_of_updates():
    torch.manual_seed(0)
    history = train(Tagger(), make_sentences(40, seed=1), TrainConfig(batch_size=4, accumulate=3))
    assert len(history) == 4
