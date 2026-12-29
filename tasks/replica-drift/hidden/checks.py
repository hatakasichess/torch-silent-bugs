"""Compares with one replica that gets the whole batch, written out by hand."""

import functools
import math

import cases
import torch
from measure import at_most, distance, true
from torch.nn import functional as F

CLOSE = 1e-6


def forward(weights, words, languages):
    x = weights["words.weight"][words]
    matrices = torch.stack([weights[f"languages.{n}.weight"] for n in range(cases.LANGUAGES)])[languages]
    shifts = torch.stack([weights[f"languages.{n}.bias"] for n in range(cases.LANGUAGES)])[languages]
    x = x + torch.tanh(torch.einsum("stw,sow->sto", x, matrices) + shifts[:, None])
    x = F.layer_norm(x, (cases.WIDTH,), weights["norm.weight"], weights["norm.bias"])
    return x @ weights["output.weight"].T + weights["output.bias"]


def train(seed, clip, batches):
    """Returns (losses, norms, weights)"""
    weights = cases.start_weights(seed)
    first = {name: torch.zeros_like(value) for name, value in weights.items()}
    second = {name: torch.zeros_like(value) for name, value in weights.items()}
    count = dict.fromkeys(weights, 0)
    losses, norms = [], []
    for words, languages, tags in batches:
        leaves = {name: value.clone().requires_grad_() for name, value in weights.items()}
        real = tags != cases.IGNORE
        logs = forward(leaves, words, languages).log_softmax(-1)[real]
        loss = -logs[torch.arange(len(logs)), tags[real]].mean()
        grads = dict(zip(leaves, torch.autograd.grad(loss, list(leaves.values()))))
        norm = math.sqrt(sum(grad.square().sum().item() for grad in grads.values()))
        losses.append(loss.item())
        norms.append(norm)
        spoken = set(languages.tolist())
        for name, grad in grads.items():
            if name.startswith("languages.") and int(name.split(".")[1]) not in spoken:
                continue
            grad = grad * min(1.0, clip / norm)
            count[name] += 1
            first[name] = 0.9 * first[name] + 0.1 * grad
            second[name] = 0.999 * second[name] + 0.001 * grad.square()
            mean = first[name] / (1 - 0.9 ** count[name])
            size = (second[name] / (1 - 0.999 ** count[name])).sqrt() + 1e-8
            weights[name] = weights[name] * (1 - cases.LR * cases.DECAY) - cases.LR * mean / size
    return losses, norms, weights


@functools.cache
def reference(seed, name):
    if name == "absent":
        return train(seed, cases.LOOSE, cases.absent(seed))
    _, clip, batches = cases.runs(seed)[name]
    return train(seed, clip, batches)


def same_weights(seen, seed, *names):
    return [
        at_most(
            distance(seen[f"{name}_weights_0"], reference(seed, name)[2]), CLOSE, f"weights after '{name}' differ by"
        )
        for name in names
    ]


def check_sentences_of_different_length(seen, seed):
    return same_weights(seen, seed, "short")


def check_languages_on_few_replicas(seen, seed):
    return same_weights(seen, seed, "languages")


def check_clipping(seen, seed):
    return same_weights(seen, seed, "clip")


def check_uneven_shares(seen, seed):
    return same_weights(seen, seed, "rest", "few")


def check_everything_together(seen, seed):
    return same_weights(seen, seed, "everything", "everything_again")


def check_replicas_stay_equal(seen, seed):
    found = []
    for name in [*cases.runs(seed), "absent"]:
        replicas = 4 if name == "absent" else cases.runs(seed)[name][0]
        apart = max(
            distance(seen.get(f"{name}_weights_{number}", {}), seen[f"{name}_weights_0"]) for number in range(replicas)
        )
        found.append(at_most(apart, CLOSE, f"replicas after '{name}' differ by"))
    return found


def check_reported_numbers(seen, seed):
    found = []
    for name in ("even", "short", "clip", "few", "everything", "everything_again"):
        losses, norms, _ = reference(seed, name)
        for kind, right in (("loss", losses), ("norm", norms)):
            far = distance(torch.tensor(seen[f"{name}_{kind}"]).double(), torch.tensor(right).double())
            found.append(at_most(far, 1e-5, f"{kind} of '{name}' differs by"))
    return found


def check_absent_language_untouched(seen, seed):
    return same_weights(seen, seed, "absent")


def check_even_batches_unchanged(seen, seed):
    return same_weights(seen, seed, "even")


def check_one_replica_unchanged(seen, seed):
    return same_weights(seen, seed, "single", "single_loose")


def check_work_is_shared(seen, seed):
    found = []
    for name in ("short", "rest", "few", "everything_again"):
        replicas, _, batches = cases.runs(seed)[name]
        sentences = len(batches[0][0])
        shares = seen[f"share_{name}"]
        found.append(at_most(max(shares), math.ceil(sentences / replicas), f"sentences on one replica in '{name}'"))
        found.append(true(sum(shares) >= sentences, f"every sentence of '{name}' goes through a replica"))
    return found
