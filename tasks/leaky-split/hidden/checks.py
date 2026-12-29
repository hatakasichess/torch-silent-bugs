import cases
import torch
from measure import at_least, at_most, distance, true

# Between the numbers of valid and wrong solutions with five seeds, see results/calibration.json.
GAP = 0.17
FIT = 0.75


def runs(seen):
    return [seen[f"run_{number}"] for number in range(cases.SPLITS)]


def check_no_machine_on_both_sides(seen, seed):
    shared = 0
    for number, run in enumerate(runs(seen)):
        _, _, machines = cases.make(cases.table_seed(seed, number))
        shared += len(set(machines[run["train_rows"]].tolist()) & set(machines[run["val_rows"]].tolist()))
    return at_most(shared, 0, "machines that are in both parts")


def check_validation_rows_do_not_influence_the_model(seen, seed):
    """The content of the validation rows is replaced. A model that never saw them stays the same."""
    clean, spoiled = seen["clean"], seen["spoiled"]
    return [
        true(clean["rows"].tolist() == spoiled["rows"].tolist(), "the split depends on the measurements"),
        at_most(distance(clean["weights"], spoiled["weights"]), 1e-6, "the weights depend on validation rows"),
        at_most(distance(clean["on_new"], spoiled["on_new"]), 0, "the predictions depend on validation rows"),
    ]


def check_estimate_holds_on_new_machines(seen, seed):
    """The mean over several tables, because one validation part has only ten machines."""
    _, labels, _ = cases.new_machines(seed)
    gaps = [run["val_accuracy"] - (run["on_new"] == labels).float().mean().item() for run in runs(seen)]
    return at_most(sum(gaps) / len(gaps), GAP, "val_accuracy is higher than the accuracy on new machines by")


def check_every_row_once(seen, seed):
    found = []
    for number, run in enumerate(runs(seen)):
        everything = list(range(len(cases.make(cases.table_seed(seed, number))[1])))
        rows = torch.cat([run["train_rows"], run["val_rows"]]).sort().values.tolist()
        found.append(true(rows == everything, "a row is missing or comes twice"))
    return found


def check_share_of_machines(seen, seed):
    expected = round(cases.MACHINES * cases.VAL_FRACTION)
    found = []
    for number, run in enumerate(runs(seen)):
        _, _, machines = cases.make(cases.table_seed(seed, number))
        # One more or less is accepted: the README does not say how a half is rounded.
        found.append(at_most(abs(len(set(machines[run["val_rows"]].tolist())) - expected), 1, "machines in validation"))
    return found


def check_seed_chooses_the_split(seen, seed):
    first, again, other = seen["seed_5"], seen["seed_5_again"], seen["seed_6"]
    return [
        true(first["rows"].tolist() == again["rows"].tolist(), "the same seed gives another split"),
        true(first["val_accuracy"] == again["val_accuracy"], "the same seed gives another accuracy"),
        true(sorted(first["rows"].tolist()) != sorted(other["rows"].tolist()), "another seed gives the same split"),
    ]


def check_val_accuracy_is_measured_on_validation_rows(seen, seed):
    found = []
    for number, run in enumerate(runs(seen)):
        _, labels, _ = cases.make(cases.table_seed(seed, number))
        rows = run["val_rows"]
        real = (run["on_table"][rows] == labels[rows]).float().mean().item()
        found.append(at_most(abs(real - run["val_accuracy"]), 1e-5, "val_accuracy differs from the predictions by"))
    return found


def check_still_learns(seen, seed):
    found = []
    for number, run in enumerate(runs(seen)):
        _, labels, _ = cases.make(cases.table_seed(seed, number))
        rows = run["train_rows"]
        accuracy = (run["on_table"][rows] == labels[rows]).float().mean().item()
        found.append(at_least(accuracy, FIT, "accuracy on the training rows"))
    return found
