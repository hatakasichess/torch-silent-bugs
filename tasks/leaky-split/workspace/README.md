# fault-detector

Finds machines that run with a fault, from vibration measurements.

- `data.py`: the `Table` with the measurements, and made-up data
- `experiment.py`: split, preparation, training and the validation number
- `tests/`: `python -m pytest tests`

`python experiment.py` runs one experiment and then tries the model on machines that were not in the data.

## What `run` does

`run(table, config)` trains on one part of the table and measures on the other part. The result has:

| Field | Meaning |
|---|---|
| `train_rows`, `val_rows` | row numbers. Every row of the table is in exactly one of them |
| `val_accuracy` | our estimate of how often the model will be right on a machine that it has never seen |
| `predict(features)` | the label for new, raw measurements |

`config.val_fraction` is the share of the machines that is kept for validation, rounded to a whole number of machines.
`config.seed` chooses the split and the start of the training. The same seed gives the same result, another seed gives
another split.

Other scripts use `Table`, `Config`, `run` and the fields of the result. Keep their names and meaning.
