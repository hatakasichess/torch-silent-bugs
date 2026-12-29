import torch

from model import Classifier
from trainer import Config, Trainer


def make_data(count, seed):
    """Three classes with a lot of noise in the labels, so a model that learns by heart gets worse."""
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(count, 10, generator=generator)
    labels = torch.stack([inputs[:, 0], inputs[:, 1] * inputs[:, 2], inputs[:, 3] - 0.3], dim=1).argmax(1)
    noisy = torch.rand(count, generator=generator) < 0.25
    return inputs, torch.where(noisy, torch.randint(3, (count,), generator=generator), labels)


if __name__ == "__main__":
    training, validation = make_data(200, seed=1), make_data(2000, seed=2)
    for eval_every in (0, 100, 5):
        torch.manual_seed(0)
        trainer = Trainer(Classifier(), Config(steps=600, eval_every=eval_every))
        trainer.fit(training, validation)
        loss, accuracy = trainer.evaluate(validation)
        print(f"eval_every={eval_every}: validation loss {loss:.3f}, accuracy {accuracy:.3f}")
