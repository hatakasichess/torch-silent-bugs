from torch import nn


class TextClassifier(nn.Module):
    def __init__(self, vocabulary=200, width=16, topics=4):
        super().__init__()
        self.words = nn.Embedding(vocabulary, width)
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, width)
        self.output = nn.Linear(width, topics)

    def forward(self, texts):
        """(texts, words per text) -> (texts, topics)"""
        return self.output(self.hidden(self.norm(self.words(texts).mean(dim=1))).relu())
