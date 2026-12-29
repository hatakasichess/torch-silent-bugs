import torch

from encoder import Encoder
from trainer import Trainer

WORDS, LENGTH, DOCUMENTS, PAIRS = 200, 8, 400, 64


def make_queries(documents, generator):
    """A query has words of its document in any order, and some words are replaced."""
    order = torch.rand(documents.shape, generator=generator).argsort(dim=1)
    noise = torch.randint(0, WORDS, documents.shape, generator=generator)
    replaced = torch.rand(documents.shape, generator=generator) < 0.4
    return torch.where(replaced, noise, documents.gather(1, order))


def train(chunk, steps=250, seed=0):
    generator = torch.Generator().manual_seed(seed)
    library = torch.randint(0, WORDS, (DOCUMENTS, LENGTH), generator=generator)
    torch.manual_seed(seed)
    trainer = Trainer(Encoder(WORDS), chunk, lr=0.3)
    for _ in range(steps):
        ids = torch.randint(0, DOCUMENTS, (PAIRS,), generator=generator)
        loss = trainer.step(make_queries(library[ids], generator), library[ids], ids)
    return trainer.encoder, library, loss


@torch.no_grad()
def found(encoder, library, seed=1):
    """The share of new queries whose nearest document is the right one"""
    encoder.eval()
    generator = torch.Generator().manual_seed(seed)
    ids = torch.arange(DOCUMENTS).repeat(5)
    queries = make_queries(library[ids], generator)
    return ((encoder(queries) @ encoder(library).T).argmax(dim=1) == ids).float().mean().item()


if __name__ == "__main__":
    for chunk in (64, 16, 4, 2):
        encoder, library, loss = train(chunk)
        share = found(encoder, library)
        print(f"chunk {chunk:2}: loss {loss:.3f}, right document found for {share:.2f} of the queries")
