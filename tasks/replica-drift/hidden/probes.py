import cases
import torch


def make_trainer(seed, replicas, clip):
    from model import Tagger
    from trainer import Trainer

    model = Tagger(cases.WORDS, cases.TAGS, cases.LANGUAGES, cases.WIDTH).double()
    model.load_state_dict(cases.start_weights(seed))
    return Trainer(model, replicas, lr=cases.LR, decay=cases.DECAY, clip=clip)


def weights(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def run(record, name, seed, replicas, clip, batches):
    trainer = make_trainer(seed, replicas, clip)
    reports = [trainer.step(*(tensor.clone() for tensor in batch)) for batch in batches]
    record(f"{name}_loss", [float(report["loss"]) for report in reports])
    record(f"{name}_norm", [float(report["norm"]) for report in reports])
    for number, model in enumerate(trainer.models):
        record(f"{name}_weights_{number}", weights(model))


def probe_runs(record, seed):
    for name, (replicas, clip, batches) in cases.runs(seed).items():
        run(record, name, seed, replicas, clip, batches)


def probe_absent(record, seed):
    run(record, "absent", seed, 4, cases.LOOSE, cases.absent(seed))


def probe_share(record, seed):
    """How many sentences does a replica get in one step?"""
    for name in ("short", "rest", "few", "everything_again"):
        replicas, clip, batches = cases.runs(seed)[name]
        trainer = make_trainer(seed, replicas, clip)
        seen = [0] * len(trainer.models)

        def count(module, inputs, output, number):
            seen[number] += len(inputs[0])

        for number, model in enumerate(trainer.models):
            model.words.register_forward_hook(lambda *args, number=number: count(*args, number))
        trainer.step(*batches[0])
        record(f"share_{name}", seen)
