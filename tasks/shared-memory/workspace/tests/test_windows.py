import sys
from pathlib import Path

import numpy
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest import backtest, make_series
from windows import WindowDataset


def test_shapes():
    dataset = WindowDataset(make_series(100), length=10, horizon=3)
    window, target = dataset[0]
    assert len(dataset) == 88
    assert window.shape == (10,) and target.shape == (3,)
    assert window.dtype == target.dtype == torch.float32


def test_window_is_normalised():
    window, _ = WindowDataset(make_series(100), length=10, horizon=3)[5]
    assert abs(window.mean()) < 1e-5
    assert abs(window.std() - 1) < 1e-5


def test_constant_series():
    window, target = WindowDataset(numpy.full(30, 7.0), length=10, horizon=3)[0]
    assert window.tolist() == [0] * 10 and target.tolist() == [0] * 3


def test_backtest_is_repeatable_on_new_data():
    assert backtest(make_series(300)) == backtest(make_series(300))
