import torch
from torch import nn


class Tagger(nn.Module):
    """Predicts the tag of every word from the word and the word before it."""

    def __init__(self, vocabulary=60, tags=5, width=24):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width)
        self.hidden = nn.Linear(2 * width, width)
        self.output = nn.Linear(width, tags)

    def forward(self, words):
        """(sentences, length) -> scores of shape (sentences, length, tags)"""
        now = self.embedding(words)
        before = torch.cat([torch.zeros_like(now[:, :1]), now[:, :-1]], dim=1)
        return self.output(torch.tanh(self.hidden(torch.cat([now, before], dim=-1))))
