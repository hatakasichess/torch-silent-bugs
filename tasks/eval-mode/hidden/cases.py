"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

INPUTS, WIDTH, CLASSES, DROPOUT = 6, 12, 3, 0.4
STEPS = 30
SETTINGS = {"steps": STEPS, "batch_size": 8, "lr": 0.05, "momentum": 0.9}


def start_weights(seed):
    """Also the running statistics, with values that a new model would not have."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, wide, high in [
        ("encoder.0", INPUTS, WIDTH),
        ("encoder.3", WIDTH, WIDTH),
        ("head.1", WIDTH, WIDTH),
        ("head.4", WIDTH, CLASSES),
    ]:
        weights[f"{name}.weight"] = 0.4 * torch.randn(high, wide, generator=generator)
        weights[f"{name}.bias"] = 0.4 * torch.randn(high, generator=generator)
    for name in ("encoder.1", "encoder.4"):
        weights[f"{name}.weight"] = 1 + 0.2 * torch.randn(WIDTH, generator=generator)
        weights[f"{name}.bias"] = 0.2 * torch.randn(WIDTH, generator=generator)
        weights[f"{name}.running_mean"] = 0.3 * torch.randn(WIDTH, generator=generator)
        weights[f"{name}.running_var"] = 0.5 + torch.rand(WIDTH, generator=generator)
        weights[f"{name}.num_batches_tracked"] = torch.tensor(7)
    return weights


def data(seed):
    """(training, validation). The validation data has another mean, so it leaves a trace in running statistics."""
    generator = torch.Generator().manual_seed(seed + 1)
    training = torch.randn(64, INPUTS, generator=generator), torch.randint(CLASSES, (64,), generator=generator)
    validation = 2 + torch.randn(40, INPUTS, generator=generator), torch.randint(CLASSES, (40,), generator=generator)
    return training, validation
