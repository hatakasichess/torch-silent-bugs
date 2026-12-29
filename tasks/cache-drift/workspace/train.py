import random

import torch
from torch.nn import functional as F

from generate import generate
from model import GPT

EVENTS, CONTEXT = 24, 24


def make_log(source, length):
    """Two events in turn change by fixed steps: a, b, a + s, b + t, a + 2s, ..."""
    a, b, s, t = source.randrange(EVENTS), source.randrange(EVENTS), source.randint(1, 3), source.randint(1, 3)
    log = []
    for number in range(length):
        step = number // 2
        log.append(1 + ((a + s * step) if number % 2 == 0 else (b + t * step)) % EVENTS)
    return log


def train(model, steps=700, batch_size=64, seed=0):
    source = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(steps):
        logs = torch.tensor([make_log(source, CONTEXT + 1) for _ in range(batch_size)])
        scores = model(logs[:, :-1])
        loss = F.cross_entropy(scores[:, 4:].flatten(0, 1), logs[:, 5:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def share_right(answers, logs, lengths):
    pairs = [(x, y) for answer, log, n in zip(answers, logs, lengths) for x, y in zip(answer, log[n:])]
    return sum(x == y for x, y in pairs) / len(pairs)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT(EVENTS + 1, 48, 4, 2, CONTEXT)
    print(f"loss {train(model):.3f}")
    source = random.Random(1)
    lengths = [source.randint(6, 16) for _ in range(40)]
    logs = [make_log(source, n + 6) for n in lengths]
    prompts = [log[:n] for log, n in zip(logs, lengths)]
    alone = [generate(model, [prompt], 6)[0] for prompt in prompts]
    print(f"one by one:   {share_right(alone, logs, lengths):.2f} of the events are right")
    print(f"in one batch: {share_right(generate(model, prompts, 6), logs, lengths):.2f} of the events are right")
