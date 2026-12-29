"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

WORDS, WIDTH, SIZE, LENGTH = 60, 24, 8, 6
LR, MOMENTUM, START_SCALE = 0.05, 0.9, 2.0
STEPS = 4
DROPOUT = 0.3


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "words.weight": (WORDS, WIDTH),
        "hidden.weight": (WIDTH, WIDTH),
        "hidden.bias": (WIDTH,),
        "output.weight": (SIZE, WIDTH),
        "output.bias": (SIZE,),
    }
    return {name: 0.4 * torch.randn(shape, generator=generator).double() for name, shape in shapes.items()}


def batches(seed, pairs, documents=None, steps=STEPS):
    """`documents`: size of the library. If it is small, documents are several times in a batch."""
    generator = torch.Generator().manual_seed(seed)
    library = torch.randint(0, WORDS, (documents or pairs * steps, LENGTH), generator=generator)
    made = []
    for number in range(steps):
        queries = torch.randint(0, WORDS, (pairs, LENGTH), generator=generator)
        if documents:
            ids = torch.randint(0, documents, (pairs,), generator=generator)
        else:
            ids = torch.arange(pairs) + number * pairs
        made.append((queries, library[ids], ids))
    return made


def runs(seed):
    """name -> (chunk, batches), all without dropout"""
    return {
        "whole": (16, batches(seed + 1, 16)),
        "whole_copies": (32, batches(seed + 2, 20, documents=8)),
        "half": (8, batches(seed + 3, 16)),
        "rest": (5, batches(seed + 4, 17)),
        "one_left": (4, batches(seed + 5, 9)),
        "single": (1, batches(seed + 6, 6)),
        "copies": (4, batches(seed + 7, 18, documents=7)),
    }


def dropout_runs(seed):
    """name -> (chunk, batches of one step)"""
    return {
        "dropout_whole": (12, batches(seed + 8, 12, steps=1)),
        "dropout": (4, batches(seed + 9, 12, steps=1)),
        "dropout_rest": (5, batches(seed + 10, 13, steps=1)),
    }


MEMORY = (4, 32)  # chunk, pairs
