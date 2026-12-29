"""Compares every interrupted run with a reference run that was never interrupted."""

import functools
import random

import cases
import torch
from measure import at_most, distance, true
from torch import nn
from torch.nn import functional as F

LIMIT = 1e-5


@functools.cache
def reference(seed):
    settings = cases.SETTINGS
    model = nn.Sequential(
        nn.Linear(cases.LENGTH, cases.WIDTH),
        nn.ReLU(),
        nn.Dropout(cases.DROPOUT),
        nn.Linear(cases.WIDTH, cases.LENGTH),
    )
    model.load_state_dict(cases.start_weights(seed))
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["lr"], momentum=settings["momentum"])
    signals, start = cases.signals(seed), cases.config_seed(seed)
    order = torch.Generator().manual_seed(start)
    torch.manual_seed(start)
    source = random.Random(start)
    batches = []
    while len(batches) < cases.TOTAL:
        batches += torch.randperm(len(signals), generator=order).split(settings["batch_size"])
    history = []
    for rows in batches[: cases.TOTAL]:
        clean = signals[rows]
        damaged = clean.clone()
        for row in damaged:
            gap = source.randint(1, settings["longest_gap"])
            place = source.randint(0, cases.LENGTH - gap)
            row[place : place + gap] = 0
        loss = F.mse_loss(model(damaged), clean)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return dict(model.state_dict()), torch.tensor(history)


def same_run(seen, seed, name):
    weights, history = reference(seed)
    got = seen[name]
    return [
        at_most(distance(got["weights"], weights), LIMIT, "the final weights differ by"),
        at_most(distance(torch.tensor(got["history"]), history), LIMIT, "the losses differ by"),
        true(got["step"] == cases.TOTAL, "wrong step"),
    ]


def check_interrupted_inside_an_epoch(seen, seed):
    return same_run(seen, seed, "inside")


def check_interrupted_at_the_end_of_an_epoch(seen, seed):
    return same_run(seen, seed, "epoch_end")


def check_interrupted_often(seen, seed):
    return same_run(seen, seed, "often")


def check_interrupted_before_the_first_step(seen, seed):
    return same_run(seen, seed, "before_start")


def check_whole_run_unchanged(seen, seed):
    return same_run(seen, seed, "whole")


def check_saving_changes_nothing(seen, seed):
    return at_most(distance(seen["saved"]["weights"], reference(seed)[0]), LIMIT, "the final weights differ by")


def check_old_checkpoint_loads(seen, seed):
    old = seen["old"]
    return [
        at_most(distance(old["weights"], old["before"]), 0, "the loaded weights differ by"),
        true(old["step"] == 10 and old["last_step"] == cases.TOTAL, "wrong step"),
        true(len(old["history"]) == cases.TOTAL - 10, "the run does not continue"),
        true(torch.tensor(old["history"]).isfinite().all(), "the loss is not finite"),
    ]
