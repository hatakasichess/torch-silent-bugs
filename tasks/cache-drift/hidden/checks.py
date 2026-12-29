"""Compares with the definition in the README: one text at a time, no padding, no cache, everything computed again."""

import functools
import math

import cases
import torch
from measure import at_most, distance
from torch.nn import functional as F

TIE = 1e-3  # two tokens with almost equal scores: rounding may decide, so both are accepted


def linear(weights, name, x):
    return F.linear(x, weights[f"{name}.weight"], weights[f"{name}.bias"])


def norm(weights, name, x):
    return F.layer_norm(x, (cases.WIDTH,), weights[f"{name}.weight"], weights[f"{name}.bias"])


@functools.cache
def reference_weights(seed):
    return {name: value.double() for name, value in cases.start_weights(seed).items()}


@functools.lru_cache(100_000)
def scores_of(seed, text):
    """(length, vocabulary) for a text that fits into the context"""
    weights, length = reference_weights(seed), len(text)
    x = weights["tokens.weight"][torch.tensor(text)] + weights["positions.weight"][:length]
    for layer in range(cases.LAYERS):
        name = f"blocks.{layer}"
        inside = norm(weights, f"{name}.norm1", x)
        query, key, value = (
            linear(weights, f"{name}.attention.{part}", inside).view(length, cases.HEADS, -1).transpose(0, 1)
            for part in ("query", "key", "value")
        )
        near = query @ key.transpose(1, 2) / math.sqrt(cases.WIDTH // cases.HEADS)
        near = near.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), -math.inf).softmax(-1)
        x = x + linear(weights, f"{name}.attention.output", (near @ value).transpose(0, 1).flatten(1))
        inside = F.gelu(linear(weights, f"{name}.feed_forward.0", norm(weights, f"{name}.norm2", x)))
        x = x + linear(weights, f"{name}.feed_forward.2", inside)
    return linear(weights, "output", norm(weights, "norm", x))


def is_right(seed, prompt, answer, max_new, stop=None):
    """Follows the answer and asks at every step whether this token is the most likely one."""
    text = list(prompt)
    for number, token in enumerate(answer):
        scores = scores_of(seed, tuple(text[-cases.CONTEXT :]))[-1]
        if not 0 <= token < cases.VOCABULARY or scores.max() - scores[token] > TIE:
            return False
        if token == stop:
            return number == len(answer) - 1
        text.append(token)
    return len(answer) == max_new


def wrong_answers(seen, seed, name):
    prompts, max_new = cases.runs(seed)[name.rsplit("_", 1)[0]]
    answers = seen[name]
    if len(answers) != len(prompts):
        return math.inf
    return sum(not is_right(seed, prompt, answer, max_new) for prompt, answer in zip(prompts, answers))


def none_wrong(seen, seed, *names):
    return [at_most(wrong_answers(seen, seed, name), 0, f"wrong answers in {name}") for name in names]


def check_batch_with_cache(seen, seed):
    return none_wrong(seen, seed, "mixed_cache", "mixed_again_cache")


def check_batch_without_cache(seen, seed):
    return none_wrong(seen, seed, "mixed_plain", "mixed_again_plain")


def check_longer_than_the_context(seen, seed):
    return none_wrong(seen, seed, "alone_long_cache", "alone_long_prompt_cache", "equal_long_cache")


def check_batch_longer_than_the_context(seen, seed):
    return none_wrong(seen, seed, "mixed_long_cache", "mixed_long_plain")


def check_stop_in_a_batch(seen, seed):
    prompts, max_new = cases.runs(seed)["mixed"]
    wrong = 0
    for stop in range(1, cases.VOCABULARY):
        answers = seen[f"stop_{stop}"]
        if len(answers) != len(prompts):
            return at_most(math.inf, 0, "wrong number of answers")
        wrong += sum(not is_right(seed, p, a, max_new, stop) for p, a in zip(prompts, answers))
    return at_most(wrong, 0, "wrong answers with a stop token")


def check_one_length_unchanged(seen, seed):
    names = ("alone_cache", "alone_plain", "equal_cache", "equal_plain", "alone_long_plain", "equal_long_plain")
    return none_wrong(seen, seed, *names, "alone_long_prompt_plain")


def check_cache_saves_work(seen, seed):
    """The prompt once and then every new token once. Half of it again is accepted, for example for a second start."""
    count, length, max_new = cases.WORK
    return at_most(seen["work_cache"], 1.5 * count * (length + max_new), "tokens that went through the network")


def check_scores_unchanged(seen, seed):
    found = []
    for length in cases.SCORED:
        right = torch.stack([scores_of(seed, tuple(text)) for text in cases.prompts([length] * 3, seed + 10)])
        found.append(at_most(distance(seen[f"scores_{length}"], right), 1e-2, f"scores of {length} tokens differ by"))
    return found
