from dataclasses import dataclass

import torch
from torch.nn import functional as F

from data import PAD_TAG, batches, make_sentences
from model import Tagger


@dataclass
class TrainConfig:
    batch_size: int = 8
    accumulate: int = 1
    epochs: int = 1
    lr: float = 0.5
    momentum: float = 0.9
    clip: float = 5.0
    shuffle: bool = True
    seed: int = 0


def loss_of(model, words, tags):
    scores = model(words)
    return F.cross_entropy(scores.flatten(0, 1), tags.flatten(), ignore_index=PAD_TAG)


def train(model, sentences, config):
    """Trains `model` in place. Returns the history: for every update, the mean loss per word over all
    sentences of that update, before the update."""
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum)
    generator = torch.Generator().manual_seed(config.seed) if config.shuffle else None
    history = []
    model.train()
    for _ in range(config.epochs):
        epoch = batches(sentences, config.batch_size, generator)
        running = 0.0
        for number, (words, tags) in enumerate(epoch, start=1):
            loss = loss_of(model, words, tags) / config.accumulate
            loss.backward()
            running += loss.item()
            if number % config.accumulate == 0 or number == len(epoch):
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
                optimizer.step()
                optimizer.zero_grad()
                history.append(running)
                running = 0.0
    return history


@torch.no_grad()
def accuracy(model, sentences):
    model.eval()
    right = total = 0
    for words, tags in batches(sentences, 64):
        real = tags != PAD_TAG
        right += ((model(words).argmax(-1) == tags) & real).sum().item()
        total += real.sum().item()
    return right / total


if __name__ == "__main__":
    training, validation = make_sentences(2000, seed=1), make_sentences(500, seed=2)
    for batch_size, accumulate in [(32, 1), (8, 4)]:
        torch.manual_seed(0)
        model = Tagger()
        history = train(model, training, TrainConfig(batch_size=batch_size, accumulate=accumulate, epochs=4))
        print(
            f"batch_size={batch_size} accumulate={accumulate}: last loss {history[-1]:.4f}, "
            f"validation accuracy {accuracy(model, validation):.4f}"
        )
