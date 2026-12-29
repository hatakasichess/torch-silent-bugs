"""Decides. Runs in its own container with the observations as data. The submission is not here."""

import json
import sys
import traceback

import torch
import wire


class Seen(dict):
    def __missing__(self, name):
        raise LookupError(f"no observation {name!r}")


def run_check(check, seen, seed):
    """A check returns one measurement or a list. Each is a number with a limit, and all must hold."""
    try:
        found = check(seen, seed)
    except LookupError as error:
        return {"passed": False, "note": str(error), "measured": []}
    except Exception:
        # Data of a wrong type or form: the submission returned something else than the documented result.
        return {"passed": False, "note": traceback.format_exc(limit=-1).strip().split("\n")[-1], "measured": []}
    found = found if isinstance(found, list) else [found]
    failed = [item for item in found if not item["ok"]]
    return {"passed": bool(found) and not failed, "note": "; ".join(item["note"] for item in failed), "measured": found}


def judge(checks, file, seed):
    try:
        with open(file, encoding="utf-8") as opened:
            seen = Seen(wire.read_observations(opened.read()))
    except Exception as error:
        return {name: {"passed": False, "note": f"malformed observations: {error}", "measured": []} for name in checks}
    return {name: run_check(check, seen, seed) for name, check in checks.items()}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, "/task")
    import checks

    found = {name.removeprefix("check_"): item for name, item in vars(checks).items() if name.startswith("check_")}
    with open("/observations/seeds.json") as opened:
        seeds = json.load(opened)
    print(json.dumps([judge(found, f"/observations/{n}.jsonl", seed) for n, seed in enumerate(seeds)]))


if __name__ == "__main__":
    main()
