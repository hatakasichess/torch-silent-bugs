"""Runs next to the submission and writes down what its code does. It never decides whether that is right.

Everything in this process can be changed by the submission. The worst that it can do is to write wrong
numbers, and the judge, which runs elsewhere, compares the numbers with its own.
"""

import json
import os
import random
import sys
import traceback

# The real standard output is kept for the observations. What the submission prints goes to the error stream.
channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)

import numpy  # noqa: E402
import torch  # noqa: E402
import wire  # noqa: E402

SEED = int(os.environ["SEED"])


def record(name, value):
    channel.write(json.dumps({"name": name, "value": wire.encode(value)}) + "\n")
    channel.flush()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path[:0] = ["/task", "/work"]
    import probes

    for name in [name for name in vars(probes) if name.startswith("probe_")]:
        random.seed(SEED)
        numpy.random.seed(SEED % 2**32)
        torch.manual_seed(SEED)
        try:
            getattr(probes, name)(record, SEED)
        except Exception:
            # The checks that need these observations will fail. The other probes still run.
            print(f"--- {name} stopped", file=sys.stderr)
            traceback.print_exc()


if __name__ == "__main__":
    main()
