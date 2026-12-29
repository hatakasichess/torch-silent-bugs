from torch import nn


def make_model(length=16, width=32, dropout=0.2):
    return nn.Sequential(nn.Linear(length, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, length))
