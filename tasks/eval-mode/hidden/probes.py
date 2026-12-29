import cases
import torch


def model_of(seed):
    from model import Classifier

    model = Classifier(cases.INPUTS, cases.WIDTH, cases.CLASSES, cases.DROPOUT)
    model.load_state_dict(cases.start_weights(seed))
    return model


def probe_fit(record, seed):
    from trainer import Config, Trainer

    for frozen in (False, True):
        for eval_every in (0, 1, 7):
            model = model_of(seed)
            torch.manual_seed(seed)  # for dropout
            trainer = Trainer(model, Config(**cases.SETTINGS, eval_every=eval_every, freeze_encoder=frozen))
            history = trainer.fit(*cases.data(seed))
            name = f"{'frozen' if frozen else 'full'}_{eval_every}"
            record(name, {"weights": dict(model.state_dict()), "history": [list(entry) for entry in history]})


def probe_evaluate(record, seed):
    """On its own, with a model that comes in training mode."""
    from trainer import Config, Trainer

    model = model_of(seed)
    trainer = Trainer(model, Config(**cases.SETTINGS))
    model.train()
    _, validation = cases.data(seed)
    record("evaluate", [list(trainer.evaluate(validation, batch_size=size)) for size in (64, 9)])
    record("weights_after_evaluate", dict(model.state_dict()))
