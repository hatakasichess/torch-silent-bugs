import cases
import torch


def read(dataset, order):
    """All items in this order, returned in the order of the series."""
    items = {index: [part.clone() for part in dataset[index]] for index in order}
    return [torch.stack([items[index][part] for index in range(len(order))]) for part in (0, 1)]


def make(values, limit=cases.LIMIT):
    from windows import WindowDataset

    return WindowDataset(values, cases.LENGTH, cases.HORIZON, limit)


def probe_first_item(record, seed):
    dataset = make(cases.series(seed))
    record("first_item", list(dataset[0]))
    record("length", len(dataset))


def probe_epochs(record, seed):
    for name, values in cases.forms(seed).items():
        dataset = make(values)
        order = cases.order(len(dataset), seed)
        record(name, [read(dataset, order), read(dataset, order), read(dataset, order[::-1])])


def probe_same_item(record, seed):
    dataset = make(cases.series(seed))
    record("same_item", [list(dataset[20]) for _ in range(3)])


def probe_given_series(record, seed):
    for name, values in cases.forms(seed).items():
        dataset = make(values)
        record(f"{name}_after_creation", torch.tensor(values))
        read(dataset, range(len(dataset)))
        record(f"{name}_after_reading", torch.tensor(values))


def probe_two_datasets(record, seed):
    values = cases.series(seed)
    make(values, limit=0.5)
    dataset = make(values)
    record("second_dataset", read(dataset, range(len(dataset))))


def probe_backtest(record, seed):
    from backtest import backtest

    values = cases.series(seed, 200)
    record("alone", float(backtest(values.copy(), **cases.BACKTEST)))
    backtest(values, **cases.FIRST)
    record("after_another", float(backtest(values, **cases.BACKTEST)))


def probe_constant(record, seed):
    record("constant", list(make(torch.full((30,), 7.0))[4]))
