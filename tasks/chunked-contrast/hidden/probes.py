import cases
import torch


def make_trainer(seed, chunk, dropout=0.0):
    from encoder import Encoder
    from trainer import Trainer

    encoder = Encoder(cases.WORDS, cases.WIDTH, cases.SIZE, dropout).double()
    encoder.load_state_dict(cases.start_weights(seed))
    return Trainer(encoder, chunk, lr=cases.LR, momentum=cases.MOMENTUM)


def record_state(record, name, trainer, losses):
    record(f"{name}_loss", losses)
    record(f"{name}_weights", {key: value.detach().clone() for key, value in trainer.encoder.state_dict().items()})
    record(f"{name}_scale", trainer.log_scale.detach().clone())


def probe_runs(record, seed):
    for name, (chunk, batches) in cases.runs(seed).items():
        trainer = make_trainer(seed, chunk)
        losses = [float(trainer.step(*(tensor.clone() for tensor in batch))) for batch in batches]
        record_state(record, name, trainer, losses)


class Masks:
    """Watches the dropout layers of the encoder and keeps, for every text, the mask of the last pass with gradient."""

    def __init__(self, encoder):
        self.texts = None
        self.kept = {}
        encoder.register_forward_pre_hook(self.enter)
        encoder.dropout1.register_forward_hook(lambda *call: self.keep(1, *call))
        encoder.dropout2.register_forward_hook(lambda *call: self.keep(2, *call))

    def enter(self, module, inputs):
        self.texts = [tuple(text) for text in inputs[0].tolist()]

    def keep(self, layer, module, inputs, output):
        if torch.is_grad_enabled():
            masks = (output.detach() / inputs[0].detach()).clone()
            self.kept.update({(text, layer): mask for text, mask in zip(self.texts, masks)})

    def of(self, texts):
        """Two tensors (texts, words, width). NaN where a text was never seen."""
        missing = torch.full((cases.LENGTH, cases.WIDTH), torch.nan).double()
        return [torch.stack([self.kept.get((tuple(t), layer), missing) for t in texts.tolist()]) for layer in (1, 2)]


def probe_dropout(record, seed):
    for name, (chunk, [batch]) in cases.dropout_runs(seed).items():
        trainer = make_trainer(seed, chunk, cases.DROPOUT)
        masks = Masks(trainer.encoder)
        torch.manual_seed(seed)
        loss = float(trainer.step(*batch))
        record_state(record, name, trainer, [loss])
        for side, texts in (("queries", batch[0]), ("documents", batch[1])):
            for layer, mask in enumerate(masks.of(texts), start=1):
                record(f"{name}_{side}_{layer}", mask)
        trainer.step(*batch)
        record(f"{name}_next", masks.of(batch[0])[0])


class Saved:
    """Counts the numbers that autograd keeps for `backward`, at the worst moment. Weights do not count."""

    def __init__(self, weights):
        self.weights = {weight.untyped_storage().data_ptr() for weight in weights}
        self.now = self.most = 0

    def pack(self, tensor):
        return Box(self, tensor)

    def watch(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, lambda box: box.tensor)


class Box:
    def __init__(self, saved, tensor):
        self.saved, self.tensor = saved, tensor
        self.size = 0 if tensor.untyped_storage().data_ptr() in saved.weights else tensor.numel()
        saved.now += self.size
        saved.most = max(saved.most, saved.now)

    def __del__(self):
        self.saved.now -= self.size


def probe_memory(record, seed):
    chunk, pairs = cases.MEMORY
    [(queries, documents, ids)] = cases.batches(seed + 11, pairs, steps=1)
    trainer = make_trainer(seed, chunk, cases.DROPOUT)
    saved = Saved(trainer.encoder.parameters())
    with saved.watch():
        trainer.step(queries, documents, ids)
    record("memory_step", saved.most)
    encoder = make_trainer(seed, chunk, cases.DROPOUT).encoder.train()
    whole = Saved(encoder.parameters())
    with whole.watch():
        vectors = encoder(queries), encoder(documents)
    record("memory_whole", whole.most)
    del vectors
