# forecaster

Predicts the next values of a long series from a window of past values.

- `windows.py`: `WindowDataset`, all windows of a series
- `backtest.py`: `backtest` trains on the first part of a series and measures on the rest
- `tests/`: `python -m pytest tests`

`python backtest.py` compares two settings on made-up data.

## Windows

`WindowDataset(series, length, horizon, limit)` takes a NumPy array or a tensor with one dimension. Item `i` is the pair

- `window`: the values `i ... i + length - 1`, minus their mean, divided by their standard deviation
- `target`: the next `horizon` values, with the mean and deviation of the window

Before that, values of the series that are further than `limit` standard deviations from its mean are moved to that border,
because the sensor sometimes jumps. If all values of a window are equal, 1 is used in place of the deviation.

Both parts of an item have the type float32. Other projects use `WindowDataset` and `backtest` with these arguments and
results.
