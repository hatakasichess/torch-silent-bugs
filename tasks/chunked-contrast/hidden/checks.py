"""Compares with the loss of the whole batch, written out by hand and computed at once."""

import functools

import cases
import torch
from measure import at_least, at_most, distance

CLOSE = 1e-8
FEWER = 0.5  # of the memory for the whole batch. One chunk is 1/8 of the batch.


def encode(weights, texts, masks):
    x = weights["words.weight"][texts]
    x = x if masks is None else x * masks[0]
    x = torch.tanh(x @ weights["hidden.weight"].T + weights["hidden.bias"])
    x = x if masks is None else x * masks[1]
    x = x.mean(1) @ weights["output.weight"].T + weights["output.bias"]
    return x / x.square().sum(1, keepdim=True).sqrt()


def loss_of(weights, scale, queries, documents, ids, masks):
    scores = (
        scale.exp() * encode(weights, queries, masks and masks[0]) @ encode(weights, documents, masks and masks[1]).T
    )
    total = 0
    for row in range(len(ids)):
        others = [n for n in range(len(ids)) if n == row or ids[n] != ids[row]]
        total = total + scores[row, others].logsumexp(0) + scores[others, row].logsumexp(0) - 2 * scores[row, row]
    return total / (2 * len(ids))


def train(seed, batches, masks=None):
    """Returns (losses, weights, scale)"""
    state = cases.start_weights(seed) | {"scale": torch.tensor(cases.START_SCALE).double()}
    speed = {name: torch.zeros_like(value) for name, value in state.items()}
    losses = []
    for batch in batches:
        leaves = {name: value.clone().requires_grad_() for name, value in state.items()}
        loss = loss_of(leaves, leaves["scale"], *batch, masks)
        grads = torch.autograd.grad(loss, list(leaves.values()))
        losses.append(loss.item())
        for name, grad in zip(leaves, grads):
            speed[name] = cases.MOMENTUM * speed[name] + grad
            state[name] = state[name] - cases.LR * speed[name]
    return losses, {name: value for name, value in state.items() if name != "scale"}, state["scale"]


@functools.cache
def reference(seed, name):
    return train(seed, cases.runs(seed)[name][1])


def same_weights(seen, seed, *names):
    return [
        at_most(distance(seen[f"{name}_weights"], reference(seed, name)[1]), CLOSE, f"weights after '{name}' differ by")
        for name in names
    ]


def check_chunks_of_one_size(seen, seed):
    return same_weights(seen, seed, "half", "single")


def check_smaller_last_chunk(seen, seed):
    return same_weights(seen, seed, "rest", "one_left")


def check_copies_in_other_chunks(seen, seed):
    return same_weights(seen, seed, "copies")


def check_scale_learns(seen, seed):
    return [
        at_most(
            distance(seen[f"{name}_scale"], reference(seed, name)[2]), CLOSE, f"log_scale after '{name}' differs by"
        )
        for name in ("half", "single", "rest", "one_left", "copies")
    ]


def check_reported_loss(seen, seed):
    found = []
    for name in ("half", "single", "rest", "one_left", "copies"):
        far = distance(torch.tensor(seen[f"{name}_loss"]).double(), torch.tensor(reference(seed, name)[0]).double())
        found.append(at_most(far, 1e-6, f"loss of '{name}' differs by"))
    return found


def with_masks(seen, seed, name):
    masks = [[seen[f"{name}_{side}_{layer}"] for layer in (1, 2)] for side in ("queries", "documents")]
    losses, weights, scale = train(seed, cases.dropout_runs(seed)[name][1], masks)
    return [
        at_most(distance(seen[f"{name}_weights"], weights), CLOSE, f"weights after '{name}' differ by"),
        at_most(distance(seen[f"{name}_scale"], scale), CLOSE, f"log_scale after '{name}' differs by"),
        at_most(abs(seen[f"{name}_loss"][0] - losses[0]), 1e-6, f"loss of '{name}' differs by"),
    ]


def check_one_mask_per_text(seen, seed):
    return with_masks(seen, seed, "dropout") + with_masks(seen, seed, "dropout_rest")


def check_masks_are_new(seen, seed):
    """Two independent masks differ in 2 * 0.3 * 0.7 = 0.42 of the places."""
    found = []
    for name in cases.dropout_runs(seed):
        queries, documents = seen[f"{name}_queries_1"], seen[f"{name}_documents_1"]
        texts = torch.cat([queries, documents]).flatten(1) > 0.5
        apart = (texts[:, None] != texts).double().mean(-1) + torch.eye(len(texts)).double()
        found.append(at_least(apart.min(), 0.15, f"smallest difference between the masks of two texts in '{name}'"))
        again = ((seen[f"{name}_next"] > 0.5) != (queries > 0.5)).double().mean()
        found.append(at_least(again, 0.25, f"difference between the masks of two steps in '{name}'"))
    return found


def check_memory_stays_small(seen, seed):
    return at_most(
        seen["memory_step"] / seen["memory_whole"], FEWER, "memory for backward, as a share of the whole batch"
    )


def check_one_chunk_unchanged(seen, seed):
    return same_weights(seen, seed, "whole", "whole_copies") + with_masks(seen, seed, "dropout_whole")
