import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import make_table
from experiment import Config, run


def test_every_row_is_used_once():
    table = make_table(seed=1)
    result = run(table, Config(steps=5))
    assert torch.cat([result.train_rows, result.val_rows]).sort().values.tolist() == list(range(len(table)))


def test_same_seed_same_result():
    table = make_table(seed=1)
    first, second = run(table, Config(steps=5)), run(table, Config(steps=5))
    assert first.val_accuracy == second.val_accuracy
    assert first.val_rows.tolist() == second.val_rows.tolist()


def test_learns():
    table = make_table(seed=1)
    result = run(table, Config())
    rows = result.train_rows
    assert (result.predict(table.features[rows]) == table.labels[rows]).float().mean() > 0.9
