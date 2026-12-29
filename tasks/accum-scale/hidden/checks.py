"""Compares with a simple reference that puts all sentences of one update through the network at once."""

import functools

import cases
import torch
from measure import at_most, distance
from torch.nn import functional as F

WEIGHTS = 1e-4
LOSS = 1e-4


def mean_loss(weights, group):
    """Sentence by sentence, without padding."""
    total, words_seen = 0.0, 0
    for words, tags in group:
        now = weights["embedding.weight"][words]
        before = torch.cat([torch.zeros_like(now[:1]), now[:-1]])
        hidden = torch.tanh(F.linear(torch.cat([now, before], -1), weights["hidden.weight"], weights["hidden.bias"]))
        scores = F.linear(hidden, weights["output.weight"], weights["output.bias"])
        total = total + F.cross_entropy(scores, tags, reduction="sum")
        words_seen += len(words)
    return total / words_seen


@functools.cache
def reference(name, seed):
    sentences, settings = cases.runs(seed)[name]
    weights = {name: value.double().requires_grad_() for name, value in cases.start_weights(seed).items()}
    optimizer = torch.optim.SGD(weights.values(), lr=settings["lr"], momentum=settings["momentum"])
    size, history = settings["batch_size"] * settings["accumulate"], []
    for _ in range(settings["epochs"]):
        for start in range(0, len(sentences), size):
            loss = mean_loss(weights, sentences[start : start + size])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights.values(), settings["clip"])
            optimizer.step()
            history.append(loss.item())
    return weights, torch.tensor(history, dtype=torch.float64)


def compare(seen, seed, name):
    weights, history = reference(name, seed)
    got = seen[name]
    got_history = torch.tensor([float(loss) for loss in got["history"]], dtype=torch.float64)
    return weights, history, got["weights"], got_history


def check_same_weights_as_large_batch(seen, seed):
    weights, _, got, _ = compare(seen, seed, "mixed")
    return at_most(distance(got, weights), WEIGHTS, "weights differ from one large batch")


def check_smaller_last_update(seen, seed):
    weights, _, got, _ = compare(seen, seed, "short_end")
    return at_most(distance(got, weights), WEIGHTS, "weights differ after an epoch that ends inside a group")


def check_mixed_lengths_and_smaller_last_update(seen, seed):
    weights, _, got, _ = compare(seen, seed, "mixed_short_end")
    return at_most(distance(got, weights), WEIGHTS, "weights differ from one large batch")


def check_history_is_mean_per_word(seen, seed):
    _, history, _, got = compare(seen, seed, "mixed")
    # Only the first update: later ones also depend on the weights, which have their own check.
    return at_most(distance(got[:1], history[:1]), LOSS, "the logged loss is not the mean per word")


def check_no_accumulation_unchanged(seen, seed):
    weights, history, got, got_history = compare(seen, seed, "single")
    return [
        at_most(distance(got, weights), WEIGHTS, "weights differ with accumulate=1"),
        at_most(distance(got_history, history), LOSS, "history differs with accumulate=1"),
    ]


def check_equal_lengths_unchanged(seen, seed):
    weights, history, got, got_history = compare(seen, seed, "even")
    return [
        at_most(distance(got, weights), WEIGHTS, "weights differ with sentences of one length"),
        at_most(distance(got_history, history), LOSS, "history differs with sentences of one length"),
    ]


def check_clip_once_per_update(seen, seed):
    weights, _, got, _ = compare(seen, seed, "even_clip")
    return at_most(distance(got, weights), WEIGHTS, "weights differ with a small clip")
