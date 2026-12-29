import numpy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from windows import WindowDataset


def backtest(series, length=16, horizon=4, limit=3.0, epochs=2, lr=0.01, test_share=0.25, seed=0):
    """Trains on the first part of the series and returns the mean squared error on the rest."""
    border = int(len(series) * (1 - test_share))
    training = WindowDataset(series[:border], length, horizon, limit)
    test = WindowDataset(series[border:], length, horizon, limit)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(length, 32), nn.Tanh(), nn.Linear(32, horizon))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for windows, targets in DataLoader(training, batch_size=32, shuffle=True, generator=order):
            loss = F.mse_loss(model(windows), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        windows, targets = next(iter(DataLoader(test, batch_size=len(test))))
        return F.mse_loss(model(windows), targets).item()


def make_series(count=1500, seed=0):
    source = numpy.random.default_rng(seed)
    time = numpy.arange(count)
    series = 20 + 3 * numpy.sin(time / 5) + 2 * numpy.sin(time / 17) + 0.3 * source.standard_normal(count)
    series[source.choice(count, 12, replace=False)] += 12
    return series.astype(numpy.float32)


if __name__ == "__main__":
    for limits in ([3.0], [2.0, 3.0]):
        series = make_series()
        print(f"one after the other: {', '.join(f'limit {n}: {backtest(series, limit=n):.4f}' for n in limits)}")
    for epochs in (1, 2, 5):
        print(f"new data, {epochs} epochs: {backtest(make_series(), epochs=epochs):.4f}")
