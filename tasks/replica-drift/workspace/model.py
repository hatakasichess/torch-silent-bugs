import torch
from torch import nn


class Tagger(nn.Module):
    def __init__(self, words=50, tags=6, languages=4, width=24):
        super().__init__()
        self.words = nn.Embedding(words, width)
        self.languages = nn.ModuleList(nn.Linear(width, width) for _ in range(languages))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, tags)

    def forward(self, words, languages):
        """(sentences, length), (sentences,) -> (sentences, length, tags)"""
        x = self.words(words)
        changed = torch.zeros_like(x)
        for language in languages.unique().tolist():
            rows = languages == language
            changed[rows] = self.languages[language](x[rows])
        return self.output(self.norm(x + torch.tanh(changed)))
