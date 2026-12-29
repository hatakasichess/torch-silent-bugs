"""Compares with a reference that writes out Adam and the decay from the README by hand."""

import functools

import cases
import torch
from measure import at_most, distance, true
from torch.nn import functional as F

LIMIT = 1e-6

MATRICES = ("words.weight", "hidden.weight", "output.weight")


def rate(step, settings):
    return settings["lr"] * min(1.0, (step + 1) / settings["warmup"])


@functools.cache
def reference(seed, name, decay_first=True):
    """The README does not say whether the decay comes before or after the Adam step, so both are possible."""
    settings = cases.RUNS[name]
    weights = {name: value.double() for name, value in cases.start_weights(seed).items()}
    first = {name: torch.zeros_like(value) for name, value in weights.items()}
    second = {name: torch.zeros_like(value) for name, value in weights.items()}
    texts, topics = cases.texts(seed)
    generator = torch.Generator().manual_seed(1)
    for step in range(settings["steps"]):
        rows = torch.randint(len(texts), (settings["batch_size"],), generator=generator)
        leaves = {name: value.clone().requires_grad_() for name, value in weights.items()}
        mean = leaves["words.weight"][texts[rows]].mean(1)
        normal = F.layer_norm(mean, (cases.WIDTH,), leaves["norm.weight"], leaves["norm.bias"])
        hidden = F.linear(normal, leaves["hidden.weight"], leaves["hidden.bias"]).relu()
        F.cross_entropy(F.linear(hidden, leaves["output.weight"], leaves["output.bias"]), topics[rows]).backward()
        for name, leaf in leaves.items():
            first[name] = 0.9 * first[name] + 0.1 * leaf.grad
            second[name] = 0.999 * second[name] + 0.001 * leaf.grad**2
            up = first[name] / (1 - 0.9 ** (step + 1))
            down = (second[name] / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8
            keep = 1 - rate(step, settings) * settings["weight_decay"] if name in MATRICES else 1.0
            change = rate(step, settings) * up / down
            weights[name] = weights[name] * keep - change if decay_first else (weights[name] - change) * keep
    return weights


def part(weights, matrices):
    return {name: value for name, value in weights.items() if (name in MATRICES) == matrices}


def check_unused_words_lose_the_documented_share(seen, seed):
    found = []
    start = cases.start_weights(seed)["words.weight"][cases.NEVER_USED].double()
    for name in ("small", "large"):
        settings, keep = cases.RUNS[name], 1.0
        for step in range(settings["steps"]):
            keep *= 1 - rate(step, settings) * settings["weight_decay"]
        got = seen[name]["weights"]["words.weight"][cases.NEVER_USED]
        found.append(at_most(distance(got, start * keep), LIMIT, "vectors of words without gradient differ by"))
    return found


def matrices(seen, seed, name):
    got = part(seen[name]["weights"], True)
    gap = min(distance(got, part(reference(seed, name, first), True)) for first in (True, False))
    return at_most(gap, LIMIT, "weight matrices differ by")


def check_small_decay(seen, seed):
    return matrices(seen, seed, "small")


def check_large_decay(seen, seed):
    return matrices(seen, seed, "large")


def check_no_decay_unchanged(seen, seed):
    gap = distance(seen["none"]["weights"], reference(seed, "none"))
    return [
        at_most(gap, LIMIT, "the model without decay differs by"),
        true(len(seen["none"]["history"]) == cases.SETTINGS["steps"], "wrong length of the history"),
    ]


def check_biases_and_normalisation_have_no_decay(seen, seed):
    """After one update, because later their gradients also depend on what happened to the matrices."""
    gap = distance(part(seen["one_step"]["weights"], False), part(reference(seed, "one_step"), False))
    return at_most(gap, LIMIT, "biases and normalisation differ by")
