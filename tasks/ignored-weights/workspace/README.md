# sensor-regression

Predicts a measurement and how uncertain it is.

- `model.py`: the network. It returns the mean and the logarithm of the variance
- `losses.py`: the loss and the error that we report
- `train.py`: `fit` and `evaluate`. `python train.py` runs an example with a broken sensor
- `tests/`: `python -m pytest tests`

## Shapes

| Name | Shape |
|---|---|
| `inputs` | (rows, inputs) |
| `targets` | (rows, 1) |
| `weights` | (rows,), not negative |
| `mean`, `log_variance` | (rows, 1) |

## Weights

A weight says how much a row counts. A row with weight 0 has no influence, and a row with weight 2 counts as much as two equal
rows with weight 1. Loss and error are weighted means over the rows of a batch: `sum(weight * value) / sum(weight)`.
So only the ratio of the weights matters, and equal weights give the usual mean.

Other projects use `Regressor`, `gaussian_loss`, `weighted_error`, `fit` and `evaluate` with these shapes.
