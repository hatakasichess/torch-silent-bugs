import cases


def probe_runs(record, seed):
    from model import Tagger
    from train import TrainConfig, train

    for name, (sentences, settings) in cases.runs(seed).items():
        model = Tagger(cases.VOCABULARY, cases.TAGS, cases.WIDTH)
        model.load_state_dict(cases.start_weights(seed))
        history = train(model, sentences, TrainConfig(**settings))
        record(name, {"weights": dict(model.state_dict()), "history": [float(loss) for loss in history]})
