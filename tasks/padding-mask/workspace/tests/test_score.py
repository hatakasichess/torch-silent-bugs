import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from model import Scorer
from score import encode, pad, score_messages


def test_encode_leaves_out_unknown_words():
    assert len(encode("help the zebra")) == 2


def test_pad():
    tokens, real = pad([[3, 4, 5], [6]])
    assert tokens.tolist() == [[3, 4, 5], [6, 0, 0]]
    assert real.tolist() == [[True, True, True], [True, False, False]]


def test_scores():
    torch.manual_seed(0)
    scores = score_messages(Scorer(), ["help my account is blocked", "thanks", "zebra"])
    assert len(scores) == 3
    assert all(0 < score < 1 for score in scores)
