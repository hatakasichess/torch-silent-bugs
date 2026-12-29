"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

VOCABULARY, WIDTH, HEADS, LAYERS = 33, 16, 2, 2


def start_weights(seed):
    generator = torch.Generator().manual_seed(seed)
    linear = [("query", WIDTH, WIDTH), ("key", WIDTH, WIDTH), ("value", WIDTH, WIDTH), ("output", WIDTH, WIDTH)]
    shapes = {"embedding.weight": (VOCABULARY, WIDTH), "head.weight": (1, WIDTH), "head.bias": (1,)}
    shapes |= {"norm.weight": (WIDTH,), "norm.bias": (WIDTH,)}
    for layer in range(LAYERS):
        for name, wide, high in [
            *((f"attention.{part}", a, b) for part, a, b in linear),
            ("feed_forward.0", WIDTH, 2 * WIDTH),
            ("feed_forward.2", 2 * WIDTH, WIDTH),
        ]:
            shapes[f"blocks.{layer}.{name}.weight"] = (high, wide)
            shapes[f"blocks.{layer}.{name}.bias"] = (high,)
        for name in ("norm1", "norm2"):
            shapes[f"blocks.{layer}.{name}.weight"] = (WIDTH,)
            shapes[f"blocks.{layer}.{name}.bias"] = (WIDTH,)
    # Larger than usual, so that attention is far from uniform and a mistake is visible.
    return {name: 0.6 * torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def messages(seed):
    """Token ids. The lengths go from 1 to 24."""
    generator = torch.Generator().manual_seed(seed + 1)
    lengths = [1, 24, 3, 9, 2, 17, 5, 12]
    return [torch.randint(1, VOCABULARY, (n,), generator=generator).tolist() for n in lengths]


TEXTS = [
    "help",
    "please help my account is blocked and the payment is lost where is the manual thanks",
    "the box is broken",
    "zebra",
    "hello how is my order today",
]


def training_batch(seed):
    """Messages and labels for one gradient."""
    generator = torch.Generator().manual_seed(seed + 2)
    return messages(seed), torch.randint(0, 2, (8,), generator=generator).float()
