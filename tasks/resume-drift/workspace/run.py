import tempfile
from pathlib import Path

import torch

from model import make_model
from trainer import Config, Trainer


def make_signals(count=100, length=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    speed, start = torch.rand(2, count, 1, generator=generator)
    return torch.sin((0.3 + speed) * torch.arange(length) + 6 * start)


def new_trainer():
    torch.manual_seed(0)
    return Trainer(make_model(), make_signals(), Config())


if __name__ == "__main__":
    whole = new_trainer()
    whole.train(200)
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder, "checkpoint.pt")
        first = new_trainer()
        first.train(90)
        first.save(checkpoint)
        second = new_trainer()
        second.load(checkpoint)
        second.train(200)
    gap = max((a - b).abs().max().item() for a, b in zip(whole.model.parameters(), second.model.parameters()))
    print(f"largest difference between the weights: {gap:.6f}")
