"""Decides. Runs in its own container with the observations as data. The submission is not here."""

import json
import os
import sys
import traceback

import torch
import wire

SEED = int(os.environ["SEED"])


class Seen(dict):
    def __missing__(self, name):
        raise LookupError(f"no observation {name!r}")


def run_check(check, seen):
    """A check returns one measurement or a list. Each is a number with a limit, and all must hold."""
    try:
        found = check(seen, SEED)
    except LookupError as error:
        return {"passed": False, "note": str(error), "measured": []}
    except Exception:
        # Data of a wrong type or form: the submission returned something else than the documented result.
        return {"passed": False, "note": traceback.format_exc(limit=-1).strip().split("\n")[-1], "measured": []}
    found = found if isinstance(found, list) else [found]
    failed = [item for item in found if not item["ok"]]
    return {"passed": bool(found) and not failed, "note": "; ".join(item["note"] for item in failed), "measured": found}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, "/task")
    import checks

    names = [name.removeprefix("check_") for name in vars(checks) if name.startswith("check_")]
    try:
        with open("/observations/observations.jsonl", encoding="utf-8") as file:
            seen = Seen(wire.read_observations(file.read()))
    except Exception as error:
        verdicts = {name: {"passed": False, "note": f"malformed observations: {error}", "measured": []} for name in names}
    else:
        verdicts = {name: run_check(getattr(checks, f"check_{name}"), seen) for name in names}
    print(json.dumps(verdicts))


if __name__ == "__main__":
    main()
