from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from data import Table, make_table


@dataclass
class Config:
    val_fraction: float = 0.25
    keep_columns: int = 16
    width: int = 32
    steps: int = 150
    lr: float = 0.01
    seed: int = 0


class Preparation:
    """Keeps the columns that say most about the label, and brings them to mean 0 and deviation 1."""

    def __init__(self, features, labels, keep_columns):
        centred = features - features.mean(0)
        relation = (centred * (labels - labels.mean())[:, None]).mean(0) / centred.std(0).clamp(min=1e-8)
        self.columns = relation.abs().topk(keep_columns).indices.sort().values
        self.mean = features[:, self.columns].mean(0)
        self.std = features[:, self.columns].std(0).clamp(min=1e-8)

    def __call__(self, features):
        return (features[:, self.columns] - self.mean) / self.std


@dataclass
class Result:
    model: nn.Module
    preparation: Preparation
    train_rows: torch.Tensor
    val_rows: torch.Tensor
    val_accuracy: float

    @torch.no_grad()
    def predict(self, features):
        """Raw features (rows, columns) -> labels 0.0 or 1.0, shape (rows,)"""
        return (self.model(self.preparation(features)).squeeze(-1) > 0).float()


def split(table, val_fraction, seed):
    """Returns the row numbers for training and for validation."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(table), generator=generator)
    count = round(len(table) * val_fraction)
    return order[count:].sort().values, order[:count].sort().values


def fit(features, labels, config):
    torch.manual_seed(config.seed)
    model = nn.Sequential(nn.Linear(features.shape[1], config.width), nn.ReLU(), nn.Linear(config.width, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    for _ in range(config.steps):
        loss = F.binary_cross_entropy_with_logits(model(features).squeeze(-1), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def run(table: Table, config: Config) -> Result:
    preparation = Preparation(table.features, table.labels, config.keep_columns)
    features = preparation(table.features)
    train_rows, val_rows = split(table, config.val_fraction, config.seed)
    model = fit(features[train_rows], table.labels[train_rows], config)
    result = Result(model, preparation, train_rows, val_rows, 0.0)
    result.val_accuracy = (result.predict(table.features[val_rows]) == table.labels[val_rows]).float().mean().item()
    return result


if __name__ == "__main__":
    for seed in range(3):
        result = run(make_table(seed=1), Config(seed=seed))
        customer = make_table(machines=100, seed=2, first_machine=1000)
        accuracy = (result.predict(customer.features) == customer.labels).float().mean().item()
        print(f"seed {seed}: val_accuracy {result.val_accuracy:.3f}, on new machines {accuracy:.3f}")
