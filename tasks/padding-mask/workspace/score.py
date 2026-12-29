import torch

WORDS = (
    "<pad> the a my is not please thanks hello account order box colour manual page question when how where today "
    "urgent now broken down lost fire leak stopped error payment blocked help immediately"
).split()
IDS = {word: number for number, word in enumerate(WORDS)}


def encode(message):
    """Unknown words are left out."""
    return [IDS[word] for word in message.lower().split() if word in IDS and word != "<pad>"]


def pad(encoded):
    """Returns (tokens, real), both of shape (messages, longest length). The length is at least 1."""
    longest = max([1, *map(len, encoded)])
    tokens = torch.zeros(len(encoded), longest, dtype=torch.long)
    real = torch.zeros(len(encoded), longest, dtype=torch.bool)
    for row, ids in enumerate(encoded):
        tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        real[row, : len(ids)] = True
    return tokens, real


@torch.no_grad()
def score_messages(model, messages, batch_size=32):
    """One score between 0 and 1 for every message, in the same order."""
    model.eval()
    scores = []
    for start in range(0, len(messages), batch_size):
        tokens, real = pad([encode(message) for message in messages[start : start + batch_size]])
        scores += model(tokens, real).sigmoid().tolist()
    return scores
