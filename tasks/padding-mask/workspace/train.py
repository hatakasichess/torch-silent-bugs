import random

import torch
from torch.nn import functional as F

from model import Scorer
from score import WORDS, encode, pad, score_messages

CALM, ALARM = WORDS[1:20], WORDS[20:]


def make_messages(count, seed):
    """A message is urgent if it has at least two alarm words and no "not"."""
    source = random.Random(seed)
    messages = []
    for _ in range(count):
        words = source.choices(CALM, k=source.randint(1, 20)) + source.sample(ALARM, source.choice([0, 1, 2, 3]))
        source.shuffle(words)
        urgent = sum(word in ALARM for word in words) >= 2 and "not" not in words
        messages.append((" ".join(words), float(urgent)))
    return messages


def train(model, messages, epochs=3, batch_size=16, lr=2e-3, seed=0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(messages), generator=generator).split(batch_size):
            batch = [messages[row] for row in rows.tolist()]
            tokens, real = pad([encode(text) for text, _ in batch])
            loss = F.binary_cross_entropy_with_logits(model(tokens, real), torch.tensor([y for _, y in batch]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


if __name__ == "__main__":
    torch.manual_seed(0)
    model = train(Scorer(), make_messages(3000, seed=1))
    held_out = make_messages(500, seed=2)
    scores = score_messages(model, [text for text, _ in held_out])
    right = sum((score > 0.5) == (label == 1) for score, (_, label) in zip(scores, held_out))
    print(f"validation accuracy {right / len(held_out):.3f}")
    print(f"first message {scores[0]:.3f}, the same message alone {score_messages(model, [held_out[0][0]])[0]:.3f}")
