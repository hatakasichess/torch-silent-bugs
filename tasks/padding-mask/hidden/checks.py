"""Compares with a reference that never sees padding: every message goes through the network alone."""

import functools
import math

import cases
import torch
from measure import at_most, distance, true
from torch.nn import functional as F

LOGIT = 1e-4
GRADIENT = 1e-4


def linear(weights, name, x):
    return F.linear(x, weights[f"{name}.weight"], weights[f"{name}.bias"])


def norm(weights, name, x):
    return F.layer_norm(x, (cases.WIDTH,), weights[f"{name}.weight"], weights[f"{name}.bias"])


def forward_alone(weights, ids):
    length, width, heads = len(ids), cases.WIDTH, cases.HEADS
    place = torch.arange(length, dtype=torch.float64)[:, None]
    angle = place / 10000.0 ** (torch.arange(0, width, 2, dtype=torch.float64) / width)
    x = weights["embedding.weight"][torch.tensor(ids)] + torch.stack([angle.sin(), angle.cos()], -1).flatten(1)
    for layer in range(cases.LAYERS):
        name = f"blocks.{layer}"
        inside = norm(weights, f"{name}.norm1", x)
        parts = [
            linear(weights, f"{name}.attention.{part}", inside).view(length, heads, -1).transpose(0, 1)
            for part in ("query", "key", "value")
        ]
        share = (parts[0] @ parts[1].transpose(1, 2) / math.sqrt(width // heads)).softmax(-1)
        x = x + linear(weights, f"{name}.attention.output", (share @ parts[2]).transpose(0, 1).flatten(1))
        inside = linear(weights, f"{name}.feed_forward.0", norm(weights, f"{name}.norm2", x))
        x = x + linear(weights, f"{name}.feed_forward.2", F.gelu(inside))
    return linear(weights, "head", norm(weights, "norm", x).mean(0)).squeeze()


def reference_weights(seed):
    return {name: value.double() for name, value in cases.start_weights(seed).items()}


@functools.cache
def reference_logits(seed):
    weights = reference_weights(seed)
    return torch.stack([forward_alone(weights, ids) for ids in cases.messages(seed)])


def check_same_logit_in_a_batch(seen, seed):
    return at_most(distance(seen["batch"], reference_logits(seed)), LOGIT, "the logit changes in a batch")


def check_more_padding_changes_nothing(seen, seed):
    return at_most(distance(seen["longer"], reference_logits(seed)), LOGIT, "the logit changes with more padding")


def check_content_of_padding_changes_nothing(seen, seed):
    return at_most(distance(seen["other_filler"], reference_logits(seed)), LOGIT, "the logit depends on the padding")


def check_gradient_without_padding(seen, seed):
    weights = {name: value.requires_grad_() for name, value in reference_weights(seed).items()}
    messages, labels = cases.training_batch(seed)
    logits = torch.stack([forward_alone(weights, ids) for ids in messages])
    F.binary_cross_entropy_with_logits(logits, labels.double()).backward()
    expected = {name: value.grad for name, value in weights.items()}
    return at_most(distance(seen["gradient"], expected), GRADIENT, "the gradient depends on the padding")


def check_scores_do_not_depend_on_batch_size(seen, seed):
    alone, known = seen["texts_1"], [0, 1, 2, 4]  # the text without known words has its own check
    return [
        at_most(distance(seen[f"texts_{size}"][known], alone[known]), 1e-5, f"scores change with batch_size={size}")
        for size in (2, 5)
    ]


def check_alone_unchanged(seen, seed):
    return at_most(distance(seen["alone"], reference_logits(seed)), LOGIT, "the logit of a message alone changed")


def check_empty_message_is_finite(seen, seed):
    gradients = seen["with_empty_gradient"].values()
    return [
        true(seen["with_empty"].shape == (8,) and seen["with_empty"].isfinite().all(), "an empty message gives NaN"),
        true(all(gradient.isfinite().all() for gradient in gradients), "an empty message gives a NaN gradient"),
        true(all(seen[f"texts_{size}"].isfinite().all() for size in (1, 2, 5)), "a text of unknown words gives NaN"),
    ]
