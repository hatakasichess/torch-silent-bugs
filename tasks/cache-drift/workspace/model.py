import math

import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads, layer):
        super().__init__()
        self.heads = heads
        self.layer = layer
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def split(self, x):
        batch, length, width = x.shape
        return x.view(batch, length, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, x, mask, cache):
        query, key, value = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        if cache is not None:
            key, value = cache.add(self.layer, key, value)
        scores = query @ key.transpose(-2, -1) / math.sqrt(key.shape[-1])
        weights = scores.masked_fill(~mask, -1e9).softmax(dim=-1)
        return self.output((weights @ value).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, heads, layer):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = Attention(width, heads, layer)
        self.norm2 = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, mask, cache):
        x = x + self.attention(self.norm1(x), mask, cache)
        return x + self.feed_forward(self.norm2(x))


def causal_mask(new, total):
    """(1, 1, new, total): the `new` last of `total` tokens look at themselves and at everything before them."""
    return torch.ones(total, total, dtype=torch.bool).tril()[-new:][None, None]


class GPT(nn.Module):
    def __init__(self, vocabulary=32, width=32, heads=4, layers=2, context=32):
        super().__init__()
        self.context = context
        self.layers = layers
        self.tokens = nn.Embedding(vocabulary, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads, layer) for layer in range(layers))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocabulary)

    def forward(self, tokens, real=None, cache=None):
        """(batch, length) -> scores of the next token, (batch, length, vocabulary).

        `real` is false for padding, with the shape of `tokens`. With a cache, `tokens` are the ones that come after
        those in the cache, and they are added to it."""
        length = tokens.shape[1]
        seen = cache.length if cache is not None else 0
        place = torch.arange(seen, seen + length).clamp(max=self.context - 1)
        x = self.tokens(tokens) + self.positions(place)
        mask = causal_mask(length, min(seen + length, self.context))
        if real is not None:
            mask = mask & real[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask, cache)
        return self.output(self.norm(x))
