"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

INPUTS, WIDTH = 3, 8
FIT = {"epochs": 4, "batch_size": 10, "lr": 0.01, "seed": 3}


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, wide, high in [
        ("body.0", INPUTS, WIDTH),
        ("body.2", WIDTH, WIDTH),
        ("mean", WIDTH, 1),
        ("log_variance", WIDTH, 1),
    ]:
        weights[f"{name}.weight"] = 0.5 * torch.randn(high, wide, generator=generator)
        weights[f"{name}.bias"] = 0.5 * torch.randn(high, generator=generator)
    return weights


def rows(seed, count=40):
    """(inputs, targets, weights). Some weights are 0."""
    generator = torch.Generator().manual_seed(seed + 1)
    weights = 3 * torch.rand(count, generator=generator)
    weights[::4] = 0
    return (
        torch.randn(count, INPUTS, generator=generator),
        2 * torch.randn(count, 1, generator=generator),
        weights,
    )


def outputs(seed, count):
    """(mean, log_variance, targets, weights) for the functions in losses.py."""
    generator = torch.Generator().manual_seed(seed + count)
    mean, log_variance, targets = (torch.randn(count, 1, generator=generator) for _ in range(3))
    return mean, log_variance, 2 * targets, 0.1 + 3 * torch.rand(count, generator=generator)


def spoil(targets, weights):
    """Other targets in the rows that do not count."""
    return torch.where(weights[:, None] == 0, targets + 50, targets)
