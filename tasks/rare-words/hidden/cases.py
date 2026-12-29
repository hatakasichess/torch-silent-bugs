"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

VOCABULARY, WIDTH, TOPICS = 40, 8, 3
NEVER_USED = slice(30, 40)  # words that are in no text
SETTINGS = {"lr": 0.01, "warmup": 15, "steps": 60, "batch_size": 8}
RUNS = {
    "none": SETTINGS | {"weight_decay": 0.0},
    "small": SETTINGS | {"weight_decay": 0.05},
    "large": SETTINGS | {"weight_decay": 1.0},
    "one_step": SETTINGS | {"weight_decay": 1.0, "steps": 1, "warmup": 1},
}


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "words.weight": (VOCABULARY, WIDTH),
        "norm.weight": (WIDTH,),
        "norm.bias": (WIDTH,),
        "hidden.weight": (WIDTH, WIDTH),
        "hidden.bias": (WIDTH,),
        "output.weight": (TOPICS, WIDTH),
        "output.bias": (TOPICS,),
    }
    return {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def texts(seed):
    generator = torch.Generator().manual_seed(seed + 1)
    return (
        torch.randint(NEVER_USED.start, (64, 5), generator=generator),
        torch.randint(TOPICS, (64,), generator=generator),
    )
