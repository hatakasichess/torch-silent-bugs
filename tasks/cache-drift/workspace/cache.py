import torch


class Cache:
    """Keys and values of every layer. Shape of each: (batch, heads, tokens seen, width per head)."""

    def __init__(self, layers, limit):
        self.keys = [None] * layers
        self.values = [None] * layers
        self.limit = limit

    @property
    def length(self):
        return 0 if self.keys[0] is None else self.keys[0].shape[2]

    def add(self, layer, keys, values):
        """Stores the new keys and values and returns all of this layer. The oldest make room if the cache is full."""
        if self.keys[layer] is not None:
            keys = torch.cat([self.keys[layer], keys], dim=2)
            values = torch.cat([self.values[layer], values], dim=2)
        self.keys[layer] = keys[:, :, -self.limit :]
        self.values[layer] = values[:, :, -self.limit :]
        return self.keys[layer], self.values[layer]
