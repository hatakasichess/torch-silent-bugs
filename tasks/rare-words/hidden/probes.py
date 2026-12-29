import cases


def probe_train(record, seed):
    from model import TextClassifier
    from optimizer import Config
    from train import train

    for name, settings in cases.RUNS.items():
        model = TextClassifier(
            cases.VOCABULARY, cases.WIDTH, cases.TOPICS
        ).double()  # small gradients are divided by small numbers here
        model.load_state_dict(cases.start_weights(seed))
        history = train(model, *cases.texts(seed), Config(**settings, seed=1))
        record(name, {"weights": dict(model.state_dict()), "history": [float(loss) for loss in history]})
