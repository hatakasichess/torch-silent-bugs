"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

VOCABULARY, WIDTH, HEADS, LAYERS, CONTEXT = 40, 16, 2, 2, 20


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    shapes = {
        "tokens.weight": (VOCABULARY, WIDTH),
        "positions.weight": (CONTEXT, WIDTH),
        "norm.weight": (WIDTH,),
        "norm.bias": (WIDTH,),
        "output.weight": (VOCABULARY, WIDTH),
        "output.bias": (VOCABULARY,),
    }
    for layer in range(LAYERS):
        name = f"blocks.{layer}"
        for part in ("query", "key", "value", "output"):
            shapes[f"{name}.attention.{part}.weight"] = (WIDTH, WIDTH)
            shapes[f"{name}.attention.{part}.bias"] = (WIDTH,)
        shapes[f"{name}.feed_forward.0.weight"] = (4 * WIDTH, WIDTH)
        shapes[f"{name}.feed_forward.0.bias"] = (4 * WIDTH,)
        shapes[f"{name}.feed_forward.2.weight"] = (WIDTH, 4 * WIDTH)
        shapes[f"{name}.feed_forward.2.bias"] = (WIDTH,)
        for part in ("norm1", "norm2"):
            shapes[f"{name}.{part}.weight"] = (WIDTH,)
            shapes[f"{name}.{part}.bias"] = (WIDTH,)
    weights = {name: 0.7 * torch.randn(shape, generator=generator) for name, shape in shapes.items()}
    # The next token must depend on the whole text and on the positions. With random shifts, some models repeat one
    # token whatever the text is, and then no mistake shows.
    for name in weights:
        if name.endswith("bias"):
            weights[name] = torch.zeros_like(weights[name])
        elif "norm" in name:
            weights[name] = torch.ones_like(weights[name])
    weights["positions.weight"] *= 2
    return weights


def prompts(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(1, VOCABULARY, (n,), generator=generator).tolist() for n in lengths]


def runs(seed):
    """name -> (prompts, max_new)"""
    return {
        "mixed": (prompts([3, 10, 6, 1, 8], seed + 1), 9),
        "mixed_again": (prompts([12, 2, 7], seed + 2), 8),
        "alone": (prompts([7], seed + 3), 10),
        "equal": (prompts([6, 6, 6, 6], seed + 4), 10),
        "alone_long": (prompts([14], seed + 5), 16),
        "alone_long_prompt": (prompts([27], seed + 6), 8),
        "mixed_long": (prompts([4, 16, 11, 25], seed + 7), 14),
        "equal_long": (prompts([13, 13, 13], seed + 8), 15),
    }


WORK = (6, 8, 12)  # prompts, length of each, new tokens: the texts fit exactly into the context
SCORED = (CONTEXT, 7)  # lengths of the texts that go through `model(tokens)`
