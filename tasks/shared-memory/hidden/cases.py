"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import numpy
import torch

LENGTH, HORIZON, LIMIT = 8, 3, 2.0
BACKTEST = {"length": 8, "horizon": 3, "limit": 3.0, "epochs": 3, "lr": 0.01, "test_share": 0.25, "seed": 5}
FIRST = BACKTEST | {"limit": 1.0, "epochs": 1, "seed": 6}


def series(seed, count=120):
    """float32, with some jumps"""
    source = numpy.random.default_rng(seed)
    values = 5 + numpy.sin(numpy.arange(count) / 4) * 2 + 0.4 * source.standard_normal(count)
    values[source.choice(count, 6, replace=False)] += 15
    return values.astype(numpy.float32)


def forms(seed):
    """The same series as the types that the README allows."""
    values = series(seed)
    return {
        "float32": values,
        "float64": values.astype(numpy.float64),
        "tensor": torch.tensor(values),
        "part": numpy.concatenate([values, values])[: len(values)],
    }


def order(count, seed):
    """Neighbours are read in a random order."""
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
