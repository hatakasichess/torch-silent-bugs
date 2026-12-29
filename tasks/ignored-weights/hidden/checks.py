"""Compares with a reference that goes through the rows one by one, so no shapes can be mixed up."""

import math

import cases
import torch
from measure import at_most, distance, true
from torch.nn import functional as F

VALUE = 1e-5
TRAINED = 1e-4


def weighted_mean(values, weights):
    return sum(w * v for v, w in zip(values, weights)) / sum(weights)


def loss_of(mean, log_variance, targets, weights):
    losses = [
        0.5 * (s + (t - m) ** 2 * torch.exp(-s))
        for m, s, t in zip(mean.flatten(), log_variance.flatten(), targets.flatten().double())
    ]
    return weighted_mean(losses, weights.double())


def error_of(mean, targets, weights):
    errors = [abs(t - m) for m, t in zip(mean.flatten().tolist(), targets.flatten().tolist())]
    return weighted_mean(errors, weights.tolist())


def functions(seen, seed, name, count):
    """(loss, gradients, error): each as a distance to the reference"""
    mean, log_variance, targets, weights = cases.outputs(seed, count)
    weights = weights if name == "own" else torch.full((count,), 2.5)
    mean, log_variance = mean.double().requires_grad_(), log_variance.double().requires_grad_()
    loss = loss_of(mean, log_variance, targets, weights)
    loss.backward()
    got = seen[f"{name}_{count}"]
    gradients = max(distance(g, v.grad) for g, v in zip(got["gradients"], (mean, log_variance), strict=True))
    return abs(got["loss"] - loss.item()), gradients, abs(got["error"] - error_of(mean, targets, weights))


def reference_fit(seed, weights):
    inputs, targets, _ = cases.rows(seed)
    parameters = {name: value.double().requires_grad_() for name, value in cases.start_weights(seed).items()}
    settings = cases.FIT
    optimizer = torch.optim.Adam(parameters.values(), lr=settings["lr"])
    generator = torch.Generator().manual_seed(settings["seed"])

    def forward(x):
        for name in ("body.0", "body.2"):
            x = torch.tanh(F.linear(x, parameters[f"{name}.weight"], parameters[f"{name}.bias"]))
        return [F.linear(x, parameters[f"{n}.weight"], parameters[f"{n}.bias"]) for n in ("mean", "log_variance")]

    for _ in range(settings["epochs"]):
        for rows in torch.randperm(len(inputs), generator=generator).split(settings["batch_size"]):
            mean, log_variance = forward(inputs[rows].double())
            loss = loss_of(mean, log_variance.clamp(-6, 6), targets[rows], weights[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return parameters


def check_loss_uses_the_weights(seen, seed):
    loss, gradients, _ = functions(seen, seed, "own", 12)
    return [at_most(loss, VALUE, "loss differs by"), at_most(gradients, VALUE, "gradient of the loss differs by")]


def check_error_uses_the_weights(seen, seed):
    _, _, error = functions(seen, seed, "own", 12)
    run = seen["fit_weighted"]
    _, targets, weights = cases.rows(seed)
    return [
        at_most(error, VALUE, "weighted_error differs by"),
        at_most(abs(run["error"] - error_of(run["mean"], targets, weights)), VALUE, "evaluate differs by"),
    ]


def check_training_uses_the_weights(seen, seed):
    expected = reference_fit(seed, cases.rows(seed)[2])
    return at_most(distance(seen["fit_weighted"]["weights"], expected), TRAINED, "the trained model differs by")


def check_weight_zero_means_no_influence(seen, seed):
    gap = distance(seen["fit_weighted"]["weights"], seen["fit_spoiled"]["weights"])
    return at_most(gap, TRAINED, "rows with weight 0 change the model by")


def check_equal_weights_unchanged(seen, seed):
    inputs, targets, _ = cases.rows(seed)
    ones = torch.ones(len(inputs))
    run = seen["fit_equal"]
    return [
        *(at_most(gap, VALUE, "loss, gradient or error differs by") for gap in functions(seen, seed, "equal", 12)),
        at_most(distance(run["weights"], reference_fit(seed, ones)), TRAINED, "the trained model differs by"),
        at_most(abs(run["error"] - error_of(run["mean"], targets, ones)), VALUE, "evaluate differs by"),
    ]


def check_single_row(seen, seed):
    return [
        true(all(math.isfinite(gap) and gap <= VALUE for gap in functions(seen, seed, name, 1)), "wrong for one row")
        for name in ("own", "equal")
    ]
