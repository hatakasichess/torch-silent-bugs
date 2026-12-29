from dataclasses import dataclass

import torch


@dataclass
class Config:
    lr: float = 0.01
    warmup: int = 20
    weight_decay: float = 0.01
    steps: int = 600
    batch_size: int = 16
    seed: int = 0


def make_optimizer(model, config):
    decayed = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    others = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    groups = [
        {"params": decayed, "weight_decay": config.weight_decay},
        {"params": others, "weight_decay": 0.0},
    ]
    return torch.optim.Adam(groups, lr=config.lr)


def learning_rate(step, config):
    """`step` counts from 0."""
    return config.lr * min(1.0, (step + 1) / config.warmup)
