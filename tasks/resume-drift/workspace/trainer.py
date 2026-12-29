import random
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Config:
    batch_size: int = 8
    lr: float = 0.05
    momentum: float = 0.9
    longest_gap: int = 5
    seed: int = 0


class Trainer:
    def __init__(self, model, signals, config):
        self.model = model
        self.signals = signals
        self.config = config
        self.optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum)
        self.step = 0
        self.order = []  # what is left of the current epoch
        self.shuffle = torch.Generator().manual_seed(config.seed)
        torch.manual_seed(config.seed)  # dropout
        random.seed(config.seed)  # damage

    def next_batch(self):
        if not self.order:
            self.order = torch.randperm(len(self.signals), generator=self.shuffle).tolist()
        rows, self.order = self.order[: self.config.batch_size], self.order[self.config.batch_size :]
        return self.signals[rows]

    def damage(self, signals):
        """Sets a random piece of every signal to zero."""
        damaged = signals.clone()
        for row in damaged:
            gap = random.randint(1, self.config.longest_gap)
            start = random.randint(0, len(row) - gap)
            row[start : start + gap] = 0
        return damaged

    def train(self, until):
        """Trains until `self.step == until` and returns the loss of every step."""
        history = []
        self.model.train()
        while self.step < until:
            signals = self.next_batch()
            loss = F.mse_loss(self.model(self.damage(signals)), signals)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.step += 1
            history.append(loss.item())
        return history

    def save(self, path):
        torch.save(
            {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "step": self.step}, path
        )

    def load(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.step = checkpoint["step"]
