from dataclasses import dataclass

import torch


@dataclass
class Table:
    features: torch.Tensor  # (rows, columns), raw sensor values
    labels: torch.Tensor  # (rows,), 1.0 for a fault
    machines: torch.Tensor  # (rows,), the number of the machine

    def __len__(self):
        return len(self.labels)


def make_table(machines=40, rows=30, columns=24, seed=0, first_machine=0):
    """Every machine is recorded `rows` times. A machine vibrates in its own way, and a fault adds a weak pattern
    that is the same for all machines. Some machines are often faulty and others hardly ever."""
    generator = torch.Generator().manual_seed(seed)
    pattern = torch.zeros(columns)
    pattern[:4] = torch.tensor([0.8, -0.8, 0.6, 0.6])
    own_way = 1.5 * torch.randn(machines, columns, generator=generator)
    often_faulty = torch.rand(machines, generator=generator) < 0.5
    number = torch.arange(machines).repeat_interleave(rows)
    chance = torch.where(often_faulty, 0.93, 0.07)[number]
    labels = (torch.rand(machines * rows, generator=generator) < chance).float()
    noise = 0.6 * torch.randn(machines * rows, columns, generator=generator)
    features = own_way[number] + noise + labels[:, None] * pattern
    scale = 10 ** torch.linspace(-1, 2, columns)
    return Table(features * scale + 5 * scale, labels, number + first_machine)
