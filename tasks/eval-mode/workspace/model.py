from torch import nn


class Classifier(nn.Module):
    def __init__(self, inputs=10, width=32, classes=3, dropout=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, classes)
        )

    def forward(self, x):
        return self.head(self.encoder(x))
