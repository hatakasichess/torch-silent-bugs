"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

WORDS, TAGS, LANGUAGES, WIDTH, LENGTH = 30, 5, 4, 12, 6
IGNORE = -100
STEPS = 6
LR, DECAY = 1e-2, 0.1
LOOSE, TIGHT = 1e6, 0.2  # limits for the norm: never reached, and always exceeded


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    shapes = {"words.weight": (WORDS, WIDTH), "output.weight": (TAGS, WIDTH), "output.bias": (TAGS,)}
    for language in range(LANGUAGES):
        shapes[f"languages.{language}.weight"] = (WIDTH, WIDTH)
        shapes[f"languages.{language}.bias"] = (WIDTH,)
    weights = {name: 0.5 * torch.randn(shape, generator=generator).double() for name, shape in shapes.items()}
    return weights | {"norm.weight": torch.ones(WIDTH).double(), "norm.bias": torch.zeros(WIDTH).double()}


def batches(seed, sentences, languages=None, short=False):
    """`languages`: of the sentences, the same in every batch. `short`: sentences have between 1 and LENGTH tags."""
    generator = torch.Generator().manual_seed(seed)
    made = []
    for _ in range(STEPS):
        words = torch.randint(0, WORDS, (sentences, LENGTH), generator=generator)
        tags = torch.randint(0, TAGS, (sentences, LENGTH), generator=generator)
        if short:
            lengths = torch.randint(1, LENGTH + 1, (sentences,), generator=generator)
            lengths[0], lengths[1:2] = LENGTH, 1
            tags[torch.arange(LENGTH) >= lengths[:, None]] = IGNORE
        if languages is None:
            spoken = torch.randint(0, LANGUAGES, (sentences,), generator=generator)
        else:
            spoken = torch.tensor(languages)
        made.append((words, spoken, tags))
    return made


def runs(seed):
    """name -> (replicas, clip, batches)

    Every run has batches of two sizes. Adam divides the gradient by its size, so a loss that is wrong by a constant
    factor would hardly change the weights."""
    same = [0, 0, 0, 0, 1, 1, 1, 1]  # with 4 replicas each one gets a sentence of both languages
    return {
        "even": (4, LOOSE, batches(seed + 1, 8, same) + batches(seed + 21, 4, [0] * 4)),
        "single": (1, TIGHT, batches(seed + 2, 7, short=True)),
        "single_loose": (1, LOOSE, batches(seed + 3, 5, short=True) + batches(seed + 23, 2, short=True)),
        "short": (4, LOOSE, batches(seed + 4, 8, same, short=True) + batches(seed + 24, 4, [0] * 4, short=True)),
        "languages": (4, LOOSE, batches(seed + 5, 8, [0, 1, 0, 2, 0, 1, 0, 0]) + batches(seed + 25, 4, [0, 2, 1, 0])),
        "clip": (4, TIGHT, batches(seed + 6, 8, same)),
        "rest": (4, LOOSE, batches(seed + 7, 6, [0] * 6) + batches(seed + 27, 3, [0] * 3)),
        "few": (4, LOOSE, batches(seed + 8, 3, [0] * 3, short=True) + batches(seed + 28, 2, [0] * 2, short=True)),
        "everything": (3, TIGHT, batches(seed + 9, 7, short=True) + batches(seed + 10, 2, short=True)),
        "everything_again": (5, TIGHT, batches(seed + 11, 12, short=True) + batches(seed + 12, 4, short=True)),
    }


def absent(seed):
    """Language 1 is in the first batches and then never again, language 3 is in none."""
    return batches(seed + 13, 8, [0, 1, 2, 0, 0, 1, 2, 0]) + batches(seed + 14, 4, [0, 0, 2, 0])
