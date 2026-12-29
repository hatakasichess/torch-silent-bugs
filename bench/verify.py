"""Grades every solution of a task and compares the verdicts with the expected ones."""

import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .grade import Observations, Verdict, judge, watch
from .task import Solution, Task, build


def watch_solution(task: Task, solution: Solution, seed: int) -> Observations:
    with tempfile.TemporaryDirectory(prefix="torch-silent-bugs-") as temporary:
        workspace = Path(temporary, "workspace")
        build(task, solution, workspace)
        return watch(task, workspace, seed)


def problem(solution: Solution, verdict: Verdict) -> str:
    """A wrong solution must fail exactly the checks that it was written for. If it failed only because of a
    typo in the patch, the table would look good and prove nothing."""
    missing = [name for name in solution.fails if name not in verdict.failed]
    extra = [name for name in verdict.failed if name not in solution.fails]
    parts = [f"should fail {', '.join(missing)}"] if missing else []
    parts += [f"should pass {name} ({verdict.checks[name]['note']})" for name in extra]
    return "; ".join(parts)


@dataclass
class Row:
    task: Task
    solution: Solution
    seed: int
    verdict: Verdict


def grade_all(tasks: list[Task], seeds: list[int], jobs: int) -> Iterator[list[Row]]:
    """Yields the rows of one task after the other."""
    with ThreadPoolExecutor(jobs) as pool:
        started = [
            [
                (solution, seed, pool.submit(watch_solution, task, solution, seed))
                for solution in task.solutions
                for seed in seeds
            ]
            for task in tasks
        ]
        for task, watched in zip(tasks, started):
            verdicts = judge(task, [future.result() for _, _, future in watched])
            yield [Row(task, solution, seed, v) for (solution, seed, _), v in zip(watched, verdicts)]


def print_table(rows: list[Row]) -> int:
    """Prints the rows of one task and returns the number of unexpected ones."""
    print(f"\n### {rows[0].task.name}: {rows[0].task.title}\n")
    print("| Solution | Verdict | Failed checks | As expected |\n|---|---|---|---|")
    unexpected = 0
    for row in rows:
        found = problem(row.solution, row.verdict)
        unexpected += bool(found)
        passed = "pass" if row.verdict.passed else "fail"
        failed = ", ".join(row.verdict.failed)
        print(f"| {row.solution.name} | {passed} | {failed} | {'no: ' + found if found else 'yes'} |", flush=True)
    return unexpected
