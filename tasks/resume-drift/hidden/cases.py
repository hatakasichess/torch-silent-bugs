"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

LENGTH, WIDTH, DROPOUT, COUNT = 12, 10, 0.3, 26
SETTINGS = {"batch_size": 4, "lr": 0.05, "momentum": 0.9, "longest_gap": 4}
EPOCH = 7  # steps; the last batch has only two signals
TOTAL = 24
STOPS = {
    "inside": [10],
    "epoch_end": [2 * EPOCH],
    "often": [1, 5, 6, 7, 13, 19, 23],
    "before_start": [0],
}


def signals(seed):
    return torch.randn(COUNT, LENGTH, generator=torch.Generator().manual_seed(seed))


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed + 1)
    shapes = {"0.weight": (WIDTH, LENGTH), "0.bias": (WIDTH,), "3.weight": (LENGTH, WIDTH), "3.bias": (LENGTH,)}
    return {name: 0.4 * torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def config_seed(seed):
    return seed % 1000
