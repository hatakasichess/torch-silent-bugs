from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Config:
    steps: int = 200
    batch_size: int = 16
    lr: float = 0.05
    momentum: float = 0.9
    eval_every: int = 100
    freeze_encoder: bool = False
    seed: int = 0


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        if config.freeze_encoder:
            for parameter in model.encoder.parameters():
                parameter.requires_grad_(False)
        trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.SGD(trained, lr=config.lr, momentum=config.momentum)

    def fit(self, training, validation):
        """`training` and `validation` are pairs (inputs, labels). The model is trained in place."""
        inputs, labels = training
        config, history = self.config, []
        generator = torch.Generator().manual_seed(config.seed)
        self.model.train()
        if config.freeze_encoder:
            self.model.encoder.eval()
        for step in range(1, config.steps + 1):
            rows = torch.randint(len(labels), (config.batch_size,), generator=generator)
            loss = F.cross_entropy(self.model(inputs[rows]), labels[rows])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if config.eval_every and step % config.eval_every == 0:
                history.append((step, *self.evaluate(validation)))
        return history

    @torch.no_grad()
    def evaluate(self, validation, batch_size=64):
        """Returns (mean loss, accuracy)."""
        inputs, labels = validation
        self.model.eval()
        loss = right = 0.0
        for start in range(0, len(labels), batch_size):
            scores = self.model(inputs[start : start + batch_size])
            expected = labels[start : start + batch_size]
            loss += F.cross_entropy(scores, expected, reduction="sum").item()
            right += (scores.argmax(-1) == expected).sum().item()
        return loss / len(labels), right / len(labels)
