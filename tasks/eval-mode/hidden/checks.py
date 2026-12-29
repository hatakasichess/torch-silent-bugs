"""Compares with a reference that trains without validation and evaluates on a separate copy of the weights."""

import functools

import cases
import torch
from measure import at_most, distance, true
from torch import nn
from torch.nn import functional as F

WEIGHTS = 1e-5
METRIC = 1e-5


def network(seed):
    width = cases.WIDTH
    model = nn.ModuleDict(
        {
            "encoder": nn.Sequential(
                nn.Linear(cases.INPUTS, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
            ),
            "head": nn.Sequential(
                nn.Dropout(cases.DROPOUT),
                nn.Linear(width, width),
                nn.ReLU(),
                nn.Dropout(cases.DROPOUT),
                nn.Linear(width, cases.CLASSES),
            ),
        }
    )
    model.load_state_dict(cases.start_weights(seed))
    return model


def metrics(weights, seed):
    """Loss and accuracy of these weights as they are used in production."""
    model = network(seed)
    model.load_state_dict(weights)
    model.eval()
    _, (inputs, labels) = cases.data(seed)
    with torch.no_grad():
        scores = model["head"](model["encoder"](inputs))
    return [F.cross_entropy(scores, labels).item(), (scores.argmax(-1) == labels).float().mean().item()]


@functools.cache
def reference(seed, frozen):
    """The weights after every step."""
    model, settings = network(seed), cases.SETTINGS
    model.train()
    if frozen:
        model["encoder"].eval()
    trained = list(model["head"].parameters() if frozen else model.parameters())
    optimizer = torch.optim.SGD(trained, lr=settings["lr"], momentum=settings["momentum"])
    (inputs, labels), _ = cases.data(seed)
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(seed)
    states = []
    for _ in range(cases.STEPS):
        rows = torch.randint(len(labels), (settings["batch_size"],), generator=generator)
        loss = F.cross_entropy(model["head"](model["encoder"](inputs[rows])), labels[rows])
        model.zero_grad()
        loss.backward()
        optimizer.step()
        states.append({name: value.detach().clone() for name, value in model.state_dict().items()})
    return states


def same_model(seen, seed, names, frozen):
    final = reference(seed, frozen)[-1]
    return [
        at_most(distance(seen[name]["weights"], final), WEIGHTS, "the trained model differs from the reference")
        for name in names
    ]


def check_validation_does_not_change_training(seen, seed):
    return same_model(seen, seed, ["full_1", "full_7"], frozen=False)


def check_validation_does_not_change_fine_tuning(seen, seed):
    return same_model(seen, seed, ["frozen_1", "frozen_7"], frozen=True)


def check_history_describes_the_model_in_production(seen, seed):
    found = []
    for frozen, name in ((False, "full"), (True, "frozen")):
        states = reference(seed, frozen)
        for every in (1, 7):
            steps = list(range(every, cases.STEPS + 1, every))
            expected = torch.tensor([metrics(states[step - 1], seed) for step in steps])
            got = seen[f"{name}_{every}"]["history"]
            found.append(true([entry[0] for entry in got] == steps, "wrong steps in the history"))
            got = torch.tensor([entry[1:] for entry in got])
            found.append(at_most(distance(got, expected), 1e-4, "the history differs from the model in production"))
    return found


def check_without_validation_unchanged(seen, seed):
    return [
        *same_model(seen, seed, ["full_0"], frozen=False),
        *same_model(seen, seed, ["frozen_0"], frozen=True),
        true(seen["full_0"]["history"] == [], "a history without validation"),
    ]


def check_frozen_encoder_stays(seen, seed):
    start = {name: value for name, value in cases.start_weights(seed).items() if name.startswith("encoder")}
    found = []
    for every in (0, 1, 7):
        got = seen[f"frozen_{every}"]["weights"]
        got = {name: value for name, value in got.items() if name.startswith("encoder")}
        found.append(at_most(distance(got, start), 0, "the frozen encoder changed"))
    return found


def check_evaluate_alone(seen, seed):
    start = cases.start_weights(seed)
    expected = torch.tensor(metrics(start, seed))
    return [
        *(at_most(distance(torch.tensor(got), expected), METRIC, "evaluate is wrong") for got in seen["evaluate"]),
        at_most(distance(seen["weights_after_evaluate"], start), 0, "evaluate changes the model"),
    ]
