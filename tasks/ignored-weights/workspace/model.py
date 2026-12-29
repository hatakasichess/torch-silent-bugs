from torch import nn


class Regressor(nn.Module):
    def __init__(self, inputs=2, width=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.mean = nn.Linear(width, 1)
        self.log_variance = nn.Linear(width, 1)

    def forward(self, inputs):
        hidden = self.body(inputs)
        return self.mean(hidden), self.log_variance(hidden).clamp(-6, 6)
