"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

VOCABULARY, TAGS, WIDTH = 30, 4, 12
PAD = -100


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "embedding.weight": (VOCABULARY, WIDTH),
        "hidden.weight": (WIDTH, 2 * WIDTH),
        "hidden.bias": (WIDTH,),
        "output.weight": (TAGS, WIDTH),
        "output.bias": (TAGS,),
    }
    return {name: 0.4 * torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def sentences(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    return [
        (torch.randint(1, VOCABULARY, (n,), generator=generator), torch.randint(0, TAGS, (n,), generator=generator))
        for n in lengths
    ]


def runs(seed):
    """name -> (sentences, settings)"""
    generator = torch.Generator().manual_seed(seed + 1)
    # Short and long sentences alternate in groups, so the batches of one update have different numbers of words.
    mixed = [int(torch.randint(1, 4, (1,), generator=generator)) + 17 * (i // 3 % 2) for i in range(48)]
    common = {"lr": 0.2, "momentum": 0.9, "clip": 1000.0, "shuffle": False}
    return {
        "mixed": (sentences(mixed, seed), common | {"batch_size": 3, "accumulate": 4, "epochs": 2}),
        "short_end": (sentences([6] * 20, seed + 2), common | {"batch_size": 2, "accumulate": 4, "epochs": 2}),
        "mixed_short_end": (sentences(mixed[:32], seed + 3), common | {"batch_size": 3, "accumulate": 4, "epochs": 2}),
        "even": (sentences([6] * 32, seed + 4), common | {"batch_size": 2, "accumulate": 4, "epochs": 2}),
        "even_clip": (
            sentences([6] * 32, seed + 4),
            common | {"batch_size": 2, "accumulate": 4, "epochs": 2, "clip": 0.05},
        ),
        "single": (sentences(mixed, seed + 5), common | {"batch_size": 5, "accumulate": 1, "epochs": 2}),
    }
