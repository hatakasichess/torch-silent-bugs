import random
import tempfile
from pathlib import Path

import cases
import torch


def new_trainer(seed):
    from model import make_model
    from trainer import Config, Trainer

    model = make_model(cases.LENGTH, cases.WIDTH, cases.DROPOUT)
    model.load_state_dict(cases.start_weights(seed))
    return Trainer(model, cases.signals(seed), Config(**cases.SETTINGS, seed=cases.config_seed(seed)))


def disturb(number):
    """A new process starts with other random states and has perhaps used them already."""
    random.seed(1000 + number)
    torch.manual_seed(1000 + number)


def weights(trainer):
    return {name: value.clone() for name, value in trainer.model.state_dict().items()}


def probe_whole(record, seed):
    trainer = new_trainer(seed)
    history = trainer.train(cases.TOTAL)
    record("whole", {"weights": weights(trainer), "history": history, "step": trainer.step})


def probe_interrupted(record, seed):
    for name, stops in cases.STOPS.items():
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder, "checkpoint.pt")
            trainer = new_trainer(seed)
            history = []
            for number, stop in enumerate(stops):
                history += trainer.train(stop)
                trainer.save(checkpoint)
                disturb(number)
                trainer = new_trainer(seed)
                trainer.load(checkpoint)
            history += trainer.train(cases.TOTAL)
        record(name, {"weights": weights(trainer), "history": history, "step": trainer.step})


def probe_save_and_go_on(record, seed):
    """The process survives: saving must not change what comes next."""
    with tempfile.TemporaryDirectory() as folder:
        trainer = new_trainer(seed)
        for stop in (3, 9, 16):
            trainer.train(stop)
            trainer.save(Path(folder, "checkpoint.pt"))
        trainer.train(cases.TOTAL)
    record("saved", {"weights": weights(trainer)})


def probe_old_checkpoint(record, seed):
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder, "old.pt")
        old = new_trainer(seed)
        old.train(10)
        data = {"model": old.model.state_dict(), "optimizer": old.optimizer.state_dict(), "step": 10}
        torch.save(data, checkpoint)
        trainer = new_trainer(seed)
        trainer.load(checkpoint)
    loaded = {"weights": weights(trainer), "step": trainer.step}
    record("old", loaded | {"before": weights(old), "history": trainer.train(cases.TOTAL), "last_step": trainer.step})
