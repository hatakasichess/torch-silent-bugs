from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, words=200, width=64, size=16, dropout=0.1):
        super().__init__()
        self.words = nn.Embedding(words, width)
        self.hidden = nn.Linear(width, width)
        self.output = nn.Linear(width, size)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, texts):
        """(texts, words) -> vectors of length 1, (texts, size)"""
        x = self.dropout1(self.words(texts))
        x = self.dropout2(self.hidden(x).tanh()).mean(dim=1)
        return F.normalize(self.output(x), dim=-1)
