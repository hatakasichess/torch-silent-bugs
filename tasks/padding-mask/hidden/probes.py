import cases
import torch
from torch.nn import functional as F


def load(seed):
    from model import Scorer

    model = Scorer(cases.VOCABULARY, cases.WIDTH, cases.HEADS, cases.LAYERS)
    model.load_state_dict(cases.start_weights(seed))
    return model.eval()


def pad(messages, length=0, filler=0):
    length = max([length, *map(len, messages)])
    tokens = torch.tensor([ids + [filler] * (length - len(ids)) for ids in messages])
    real = torch.tensor([[place < len(ids) for place in range(length)] for ids in messages])
    return tokens, real


def probe_alone(record, seed):
    model = load(seed)
    with torch.no_grad():
        record("alone", torch.cat([model(*pad([ids])) for ids in cases.messages(seed)]))


def probe_batch(record, seed):
    model = load(seed)
    with torch.no_grad():
        record("batch", model(*pad(cases.messages(seed))))
        record("longer", model(*pad(cases.messages(seed), length=40)))
        record("other_filler", model(*pad(cases.messages(seed), length=40, filler=7)))


def probe_gradient(record, seed):
    model = load(seed)
    messages, labels = cases.training_batch(seed)
    F.binary_cross_entropy_with_logits(model(*pad(messages)), labels).backward()
    record("gradient", {name: parameter.grad for name, parameter in model.named_parameters()})


def probe_empty(record, seed):
    model = load(seed)
    messages = cases.messages(seed)
    messages[2] = []
    tokens, real = pad(messages)
    logits = model(tokens, real)
    record("with_empty", logits)
    logits.sum().backward()
    record("with_empty_gradient", {name: parameter.grad for name, parameter in model.named_parameters()})


def probe_texts(record, seed):
    from score import score_messages

    model = load(seed)
    for size in (1, 2, 5):
        record(f"texts_{size}", torch.tensor(score_messages(model, cases.TEXTS, batch_size=size)))
