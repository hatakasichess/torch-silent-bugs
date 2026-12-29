"""Compares with windows that are computed one by one from a fresh copy of the series."""

import functools

import cases
import torch
from measure import at_most, distance, true
from torch import nn
from torch.nn import functional as F

WINDOW = 1e-4
ERROR = 1e-4


def clean(values, limit):
    values = torch.tensor(values).float()
    mean, deviation = values.mean(), values.std()
    return values.clamp(mean - limit * deviation, mean + limit * deviation)


def windows(values, length, horizon, limit):
    values = clean(values, limit)
    inputs, targets = [], []
    for start in range(len(values) - length - horizon + 1):
        window = values[start : start + length].clone()
        target = values[start + length : start + length + horizon].clone()
        inputs.append((window - window.mean()) / window.std())
        targets.append((target - window.mean()) / window.std())
    return torch.stack(inputs), torch.stack(targets)


@functools.cache
def expected(seed):
    return windows(cases.series(seed), cases.LENGTH, cases.HORIZON, cases.LIMIT)


@functools.cache
def reference_backtest(seed):
    s, values = cases.BACKTEST, cases.series(seed, 200)
    border = int(len(values) * (1 - s["test_share"]))
    inputs, targets = windows(values[:border], s["length"], s["horizon"], s["limit"])
    torch.manual_seed(s["seed"])
    model = nn.Sequential(nn.Linear(s["length"], 32), nn.Tanh(), nn.Linear(32, s["horizon"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=s["lr"])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(inputs, targets),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(s["seed"]),
    )
    for _ in range(s["epochs"]):
        for batch, target in loader:
            optimizer.zero_grad()
            F.mse_loss(model(batch), target).backward()
            optimizer.step()
    inputs, targets = windows(values[border:], s["length"], s["horizon"], s["limit"])
    with torch.no_grad():
        return F.mse_loss(model(inputs), targets).item()


def far(got, seed):
    return max(distance(a, b) for a, b in zip(got, expected(seed), strict=True))


def check_same_item_twice(seen, seed):
    right = [part[20] for part in expected(seed)]
    return [
        at_most(max(distance(a, b) for a, b in zip(item, right, strict=True)), WINDOW, "an item read again differs by")
        for item in seen["same_item"]
    ]


def check_windows_in_every_epoch(seen, seed):
    return [
        at_most(far(epoch, seed), WINDOW, "windows differ from the series by")
        for name in cases.forms(seed)
        for epoch in seen[name]
    ]


def check_given_series_stays(seen, seed):
    return [
        at_most(distance(seen[f"{name}_{when}"], torch.tensor(values)), 0, "the series of the caller changed by")
        for name, values in cases.forms(seed).items()
        for when in ("after_creation", "after_reading")
    ]


def check_second_dataset(seen, seed):
    return at_most(far(seen["second_dataset"], seed), WINDOW, "windows of a second dataset differ by")


def check_backtest(seen, seed):
    right = reference_backtest(seed)
    return at_most(abs(seen["alone"] - right), ERROR, "the error of a run differs by")


def check_backtest_after_another(seen, seed):
    right = reference_backtest(seed)
    return at_most(abs(seen["after_another"] - right), ERROR, "the error of a second run differs by")


def check_first_item_unchanged(seen, seed):
    right = [part[0] for part in expected(seed)]
    gap = max(distance(a, b) for a, b in zip(seen["first_item"], right, strict=True))
    return [
        at_most(gap, WINDOW, "the first item differs by"),
        true(seen["length"] == len(expected(seed)[0]), "wrong number of items"),
        true(all(part.dtype == torch.float32 for part in seen["first_item"]), "wrong type"),
    ]


def check_constant_window(seen, seed):
    window, target = seen["constant"]
    return [
        at_most(distance(window, torch.zeros(cases.LENGTH)), 0, "a constant window differs by"),
        at_most(distance(target, torch.zeros(cases.HORIZON)), 0, "a constant target differs by"),
    ]
