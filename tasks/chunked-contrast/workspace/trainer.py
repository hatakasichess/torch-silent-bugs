import torch

from contrast import contrast


class Trainer:
    def __init__(self, encoder, chunk, lr=0.1, momentum=0.9):
        self.encoder = encoder
        self.chunk = chunk
        self.log_scale = torch.nn.Parameter(torch.tensor(2.0, dtype=encoder.output.weight.dtype))
        self.optimizer = torch.optim.SGD([*encoder.parameters(), self.log_scale], lr=lr, momentum=momentum)

    def step(self, queries, documents, ids):
        self.encoder.train()
        self.optimizer.zero_grad()
        total = 0.0
        parts = list(zip(queries.split(self.chunk), documents.split(self.chunk), ids.split(self.chunk)))
        for part_queries, part_documents, part_ids in parts:
            loss = contrast(self.encoder(part_queries), self.encoder(part_documents), part_ids, self.log_scale)
            loss = loss / len(parts)
            loss.backward()
            total += loss.item()
        self.optimizer.step()
        return total
