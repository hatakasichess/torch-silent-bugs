"""Sentences as lists of word ids, and one tag per word."""

import torch

PAD_WORD = 0
PAD_TAG = -100


def make_sentences(count, vocabulary=60, tags=5, longest=24, seed=0):
    """The tag depends on the word and on the word before it."""
    generator = torch.Generator().manual_seed(seed)
    sentences = []
    for _ in range(count):
        length = int(torch.randint(2, longest + 1, (1,), generator=generator))
        words = torch.randint(1, vocabulary, (length,), generator=generator)
        before = torch.cat([torch.zeros(1, dtype=torch.long), words[:-1]])
        sentences.append((words, (words + 2 * before) % tags))
    return sentences


def pad_batch(sentences):
    """Returns (words, tags), both of shape (sentences, longest length)."""
    words = torch.nn.utils.rnn.pad_sequence([w for w, _ in sentences], batch_first=True, padding_value=PAD_WORD)
    tags = torch.nn.utils.rnn.pad_sequence([t for _, t in sentences], batch_first=True, padding_value=PAD_TAG)
    return words, tags


def batches(sentences, batch_size, generator=None):
    """One epoch. The order is random if there is a generator."""
    count = len(sentences)
    order = torch.randperm(count, generator=generator).tolist() if generator else range(count)
    chosen = [sentences[i] for i in order]
    return [pad_batch(chosen[start : start + batch_size]) for start in range(0, count, batch_size)]
