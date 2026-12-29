import torch

PAD = 0


def pad_left(texts):
    """Returns (tokens, real), both (texts, longest length). The texts end in the last column, so that the newest token
    of every text is in the same place."""
    longest = max(map(len, texts))
    tokens = torch.full((len(texts), longest), PAD)
    real = torch.zeros(len(texts), longest, dtype=torch.bool)
    for row, text in enumerate(texts):
        tokens[row, longest - len(text) :] = torch.tensor(text)
        real[row, longest - len(text) :] = True
    return tokens, real
