"""python -m bench verify | grade | calibrate"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .calibrate import calibrate
from .grade import SEED, grade
from .sandbox import HarnessError, ensure_image
from .task import load_task, task_names
from .verify import print_table, start


def verify(options) -> int:
    tasks = [load_task(name) for name in options.tasks or task_names()]
    with ThreadPoolExecutor(options.jobs) as pool:
        rows = start(tasks, [options.seed], pool)
        unexpected = print_table(rows)
    print(f"\n{len(rows)} verdicts, {unexpected} not as expected (seed {options.seed})")
    return int(unexpected > 0)


def grade_folder(options) -> int:
    verdict = grade(load_task(options.task), options.folder, options.seed)
    for name, check in verdict.checks.items():
        print(f"{'pass' if check['passed'] else 'FAIL'}  {name}  {check['note']}")
    if options.log:
        print(verdict.log)
    print("solved" if verdict.passed else "not solved")
    return int(not verdict.passed)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bench")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("verify", help="grade all solutions and compare with the expected verdicts")
    command.add_argument("tasks", nargs="*")
    command.add_argument("--jobs", type=int, default=3, help="containers at once; each has one CPU and 1 GB")
    command.add_argument("--seed", type=int, default=SEED)
    command.set_defaults(run=verify)

    command = commands.add_parser("grade", help="grade one folder")
    command.add_argument("task")
    command.add_argument("folder", type=Path)
    command.add_argument("--seed", type=int, default=SEED)
    command.add_argument("--log", action="store_true", help="show the error output of the submission")
    command.set_defaults(run=grade_folder)

    command = commands.add_parser("calibrate", help="verify with several seeds and store the distance to every limit")
    command.add_argument("tasks", nargs="*")
    command.add_argument("--jobs", type=int, default=3)
    command.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    command.set_defaults(run=lambda o: calibrate(o.tasks or task_names(), o.seeds, o.jobs))

    options = parser.parse_args()
    try:
        ensure_image()
        return options.run(options)
    except HarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
