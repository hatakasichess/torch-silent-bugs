import cases
import torch


def probe_functions(record, seed):
    from losses import gaussian_loss, weighted_error

    for count in (12, 1):
        mean, log_variance, targets, weights = cases.outputs(seed, count)
        for name, used in (("own", weights), ("equal", torch.full((count,), 2.5))):
            inputs = mean.clone().requires_grad_(), log_variance.clone().requires_grad_()
            loss = gaussian_loss(*inputs, targets, used)
            loss.backward()
            record(
                f"{name}_{count}",
                {
                    "loss": float(loss),
                    "gradients": [value.grad for value in inputs],
                    "error": float(weighted_error(mean, targets, used)),
                },
            )


def probe_fit(record, seed):
    from model import Regressor
    from train import evaluate, fit

    inputs, targets, weights = cases.rows(seed)
    runs = {
        "weighted": (targets, weights),
        "spoiled": (cases.spoil(targets, weights), weights),
        "equal": (targets, torch.ones(len(weights))),
    }
    for name, (used_targets, used_weights) in runs.items():
        model = Regressor(cases.INPUTS, cases.WIDTH)
        model.load_state_dict(cases.start_weights(seed))
        fit(model, inputs, used_targets, used_weights, **cases.FIT)
        record(
            f"fit_{name}",
            {
                "weights": dict(model.state_dict()),
                "mean": model(inputs)[0],
                "error": float(evaluate(model, inputs, used_targets, used_weights)),
            },
        )
