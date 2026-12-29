import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from batch import pad_left
from generate import generate
from model import GPT


def small_model():
    torch.manual_seed(0)
    return GPT(vocabulary=20, width=16, heads=2, layers=2, context=16)


def test_pad_left():
    tokens, real = pad_left([[5, 6, 7], [8]])
    assert tokens.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert real.tolist() == [[True, True, True], [False, False, True]]


def test_cache_gives_the_same_answer():
    prompts = [[1, 2, 3, 4], [9, 8, 7, 6]]
    model = small_model()
    assert generate(model, prompts, 8, use_cache=True) == generate(model, prompts, 8, use_cache=False)


def test_stop():
    model = small_model()
    answer = generate(model, [[3, 1, 2]], 8)[0]
    stopped = generate(model, [[3, 1, 2]], 8, stop=answer[2])[0]
    assert stopped == answer[: answer.index(answer[2]) + 1]
