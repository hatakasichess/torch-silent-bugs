import cases


def probe_experiments(record, seed):
    from data import Table
    from experiment import Config, run

    new_features, _, _ = cases.new_machines(seed)
    for number in range(cases.SPLITS):
        table = Table(*cases.make(cases.table_seed(seed, number)))
        result = run(table, Config(val_fraction=cases.VAL_FRACTION, seed=number))
        record(
            f"run_{number}",
            {
                "train_rows": result.train_rows,
                "val_rows": result.val_rows,
                "val_accuracy": float(result.val_accuracy),
                "on_table": result.predict(table.features),
                "on_new": result.predict(new_features),
            },
        )


def probe_influence(record, seed):
    from data import Table
    from experiment import Config, run

    features, labels, machines = cases.make(cases.table_seed(seed, 0))
    new_features, _, _ = cases.new_machines(seed)
    config = Config(val_fraction=cases.VAL_FRACTION, seed=0)
    first = run(Table(features, labels, machines), config)
    second = run(Table(*cases.spoil(features, labels, first.val_rows), machines), config)
    for name, result in (("clean", first), ("spoiled", second)):
        weights = {key: value for key, value in result.model.state_dict().items()}
        record(name, {"rows": result.val_rows, "weights": weights, "on_new": result.predict(new_features)})


def probe_seeds(record, seed):
    from data import Table
    from experiment import Config, run

    table = Table(*cases.make(cases.table_seed(seed, 1)))
    for name, number in (("seed_5", 5), ("seed_5_again", 5), ("seed_6", 6)):
        result = run(table, Config(val_fraction=cases.VAL_FRACTION, seed=number, steps=5))
        record(name, {"rows": result.val_rows, "val_accuracy": float(result.val_accuracy)})
