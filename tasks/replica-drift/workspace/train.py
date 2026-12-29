import torch

from loss import IGNORE
from model import Tagger
from trainer import Trainer

WORDS, TAGS, LANGUAGES, LENGTH = 50, 6, 4, 12
SHARE = torch.tensor([0.88, 0.04, 0.04, 0.04])  # most sentences are in the first language


def make_sentences(count, rules, generator):
    """The tag of a word depends on the language. Most sentences are short."""
    languages = torch.multinomial(SHARE, count, replacement=True, generator=generator)
    words = torch.randint(0, WORDS, (count, LENGTH), generator=generator)
    tags = rules[languages[:, None], words]
    lengths = 1 + (torch.rand(count, generator=generator) ** 3 * LENGTH).long()
    tags[torch.arange(LENGTH) >= lengths[:, None]] = IGNORE
    return words, languages, tags


def train(replicas, steps=600, sentences=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    rules = torch.randint(0, TAGS, (LANGUAGES, WORDS), generator=generator)
    torch.manual_seed(seed)
    trainer = Trainer(Tagger(WORDS, TAGS, LANGUAGES), replicas, lr=5e-3, clip=0.5)
    for _ in range(steps):
        trainer.step(*make_sentences(sentences, rules, generator))
    return trainer, rules


@torch.no_grad()
def mistakes(model, rules):
    """The share of wrong tags in every language, over all words"""
    words = torch.arange(WORDS).repeat(LANGUAGES, 1)
    found = model(words, torch.arange(LANGUAGES)).argmax(dim=-1)
    return (found != rules).float().mean(dim=1)


if __name__ == "__main__":
    for replicas in (1, 4):
        trainer, rules = train(replicas)
        shares = " ".join(f"{share:.2f}" for share in mistakes(trainer.models[0], rules).tolist())
        print(f"{replicas} replicas: wrong tags per language {shares}")
