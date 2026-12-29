import torch

from losses import gaussian_loss, weighted_error
from model import Regressor


def fit(model, inputs, targets, weights, epochs=60, batch_size=32, lr=0.01, seed=0):
    """Trains in place and returns the loss of every batch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    model.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(inputs), generator=generator).split(batch_size):
            mean, log_variance = model(inputs[rows])
            loss = gaussian_loss(mean, log_variance, targets[rows], weights[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(loss.item())
    return history


@torch.no_grad()
def evaluate(model, inputs, targets, weights):
    """The weighted absolute error over all rows."""
    model.eval()
    mean, _ = model(inputs)
    return weighted_error(mean, targets, weights).item()


def make_data(count=800, seed=0):
    """A smooth surface. The rows with a first input above 0.5 come from a sensor that shows 3 too much."""
    generator = torch.Generator().manual_seed(seed)
    inputs = 2 * torch.rand(count, 2, generator=generator) - 1
    targets = torch.sin(3 * inputs[:, :1]) + inputs[:, 1:] ** 2 + 0.1 * torch.randn(count, 1, generator=generator)
    broken = (inputs[:, 0] > 0.5) & (torch.rand(count, generator=generator) < 0.7)
    return inputs, targets + 3 * broken[:, None], broken


if __name__ == "__main__":
    inputs, targets, broken = make_data()
    good = ~broken
    for name, weights in [("all rows", torch.ones(len(inputs))), ("without the broken sensor", good.float())]:
        torch.manual_seed(0)
        model = Regressor()
        fit(model, inputs, targets, weights)
        error = evaluate(model, inputs[good], targets[good], torch.ones(int(good.sum())))
        print(f"{name}: error on the good rows {error:.3f}")
