import copy

import torch

from loss import tag_loss
from replicas import average_gradients, split


class Trainer:
    def __init__(self, model, replicas=1, lr=1e-3, decay=0.01, clip=1.0):
        self.models = [model] + [copy.deepcopy(model) for _ in range(replicas - 1)]
        self.optimizers = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=decay) for m in self.models]
        self.clip = clip

    def step(self, words, languages, tags):
        for optimizer in self.optimizers:
            optimizer.zero_grad()
        parts = split((words, languages, tags), len(self.models))
        losses, norms = [], []
        for model, (part_words, part_languages, part_tags) in zip(self.models, parts):
            loss = tag_loss(model(part_words, part_languages), part_tags)
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip))
            losses.append(loss.detach())
        average_gradients(self.models[: len(parts)])
        for optimizer in self.optimizers:
            optimizer.step()
        return {"loss": torch.stack(losses).mean().item(), "norm": torch.stack(norms).mean().item()}
