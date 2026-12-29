"""python -m bench verify | grade | calibrate | models | regrade | report"""

import argparse
import sys
from pathlib import Path

from .calibrate import calibrate
from .grade import SEED, grade
from .models import regrade, run_models
from .report import report
from .sandbox import HarnessError, ensure_image
from .task import load_task, task_names
from .verify import grade_all, print_table


def verify(options) -> int:
    tasks = [load_task(name) for name in options.tasks or task_names()]
    count = unexpected = 0
    for rows in grade_all(tasks, [options.seed], options.jobs):
        count += len(rows)
        unexpected += print_table(rows)
    print(f"\n{count} verdicts, {unexpected} not as expected (seed {options.seed})")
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

    command = commands.add_parser("models", help="give the tasks to models through Claude Code; uses your account")
    command.add_argument("tasks", nargs="*")
    command.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-6,claude-opus-5-6")
    command.add_argument("--attempts", type=int, default=1)
    command.add_argument("--total", type=float, required=True, help="limit in USD at list prices, with earlier runs")
    command.add_argument("--each", type=float, default=2, help="limit of one attempt in USD")
    command.add_argument("--at-once", type=int, default=2)
    command.set_defaults(
        run=lambda o: run_models(o.tasks or task_names(), o.models.split(","), o.attempts, o.total, o.each, o.at_once)
    )

    command = commands.add_parser("regrade", help="grade the stored answers of the models again")
    command.add_argument("--jobs", type=int, default=3)
    command.add_argument("--seed", type=int, default=SEED)
    command.set_defaults(run=lambda o: regrade(o.jobs, o.seed))

    command = commands.add_parser("report", help="write the tables of the README from the stored results")
    command.add_argument("--check", action="store_true", help="change nothing; fail if the README is out of date")
    command.set_defaults(run=lambda o: report(o.check), no_docker=True)

    options = parser.parse_args()
    try:
        if not getattr(options, "no_docker", False):
            ensure_image()
        return options.run(options)
    except HarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
