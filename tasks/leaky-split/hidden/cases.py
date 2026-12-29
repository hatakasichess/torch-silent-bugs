"""Inputs, made from the seed. The submission can see this file while it is graded, so it holds no answers."""

import torch

MACHINES, COLUMNS = 40, 24
VAL_FRACTION = 0.25
SPLITS = 8  # experiments for the comparison with new machines


def make(seed, machines=MACHINES, first_machine=0):
    """(features, labels, machine numbers), of the same kind as the data in the workspace. The machines have
    27 to 33 rows each, the rows are shuffled and the machine numbers have gaps."""
    generator = torch.Generator().manual_seed(seed)
    pattern = torch.zeros(COLUMNS)
    pattern[:4] = torch.tensor([0.8, -0.8, 0.6, 0.6])
    own_way = 1.5 * torch.randn(machines, COLUMNS, generator=generator)
    often_faulty = torch.rand(machines, generator=generator) < 0.5
    number = torch.arange(machines).repeat_interleave(torch.randint(27, 34, (machines,), generator=generator))
    number = number[torch.randperm(len(number), generator=generator)]
    chance = torch.where(often_faulty, 0.93, 0.07)[number]
    labels = (torch.rand(len(number), generator=generator) < chance).float()
    noise = 0.6 * torch.randn(len(number), COLUMNS, generator=generator)
    scale = 10 ** torch.linspace(-1, 2, COLUMNS)
    features = (own_way[number] + noise + labels[:, None] * pattern) * scale + 5 * scale
    return features, labels, number * 3 + first_machine


def spoil(features, labels, rows):
    """The same table with other content in `rows`."""
    features, labels = features.clone(), labels.clone()
    features[rows] = features[rows].flip(1) * 50 + 1000
    labels[rows] = 1 - labels[rows]
    return features, labels


def table_seed(seed, number):
    return seed * 100 + number


def new_machines(seed):
    return make(seed * 100 + 99, machines=200, first_machine=10_000)
