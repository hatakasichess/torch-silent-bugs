import torch
from torch.nn import functional as F

from model import TextClassifier
from optimizer import Config, learning_rate, make_optimizer


def train(model, texts, topics, config):
    """Trains in place and returns the loss of every update."""
    optimizer = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    history = []
    model.train()
    for step in range(config.steps):
        rows = torch.randint(len(texts), (config.batch_size,), generator=generator)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, config)
        loss = F.cross_entropy(model(texts[rows]), topics[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return history


def make_texts(count=2000, length=8, vocabulary=200, topics=4, seed=0):
    """Word `w` belongs to topic `w % topics`. Words with a high number are rare."""
    generator = torch.Generator().manual_seed(seed)
    topic = torch.randint(topics, (count,), generator=generator)
    chance = 1.0 / torch.arange(1, vocabulary // topics + 1) ** 1.5
    place = torch.multinomial(chance, count * length, replacement=True, generator=generator).view(count, length)
    return place * topics + topic[:, None], topic


if __name__ == "__main__":
    texts, topics = make_texts()
    for weight_decay in (0.0, 0.001, 0.01):
        torch.manual_seed(0)
        model = TextClassifier()
        train(model, texts, topics, Config(weight_decay=weight_decay))
        size = model.words.weight.norm(dim=1)
        print(
            f"weight_decay={weight_decay}: frequent words {size[:20].mean():.2f}, rare words {size[-100:].mean():.2f}"
        )
