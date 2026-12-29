"""Grades every solution of a task and compares the verdicts with the expected ones."""

import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .grade import Verdict, grade
from .task import Solution, Task, build


def grade_solution(task: Task, solution: Solution, seed: int) -> Verdict:
    with tempfile.TemporaryDirectory(prefix="torch-silent-bugs-") as temporary:
        workspace = Path(temporary, "workspace")
        build(task, solution, workspace)
        return grade(task, workspace, seed)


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
    verdict: Future


def start(tasks: list[Task], seeds: list[int], pool: ThreadPoolExecutor) -> list[Row]:
    return [
        Row(task, solution, seed, pool.submit(grade_solution, task, solution, seed))
        for task in tasks
        for solution in task.solutions
        for seed in seeds
    ]


def print_table(rows: list[Row]) -> int:
    """Waits for the rows, prints them and returns the number of unexpected ones."""
    unexpected, current = 0, None
    for row in rows:
        if row.task is not current:
            current = row.task
            print(f"\n### {row.task.name}: {row.task.title}\n")
            print("| Solution | Verdict | Failed checks | As expected |\n|---|---|---|---|")
        verdict = row.verdict.result()
        found = problem(row.solution, verdict)
        unexpected += bool(found)
        passed = "pass" if verdict.passed else "fail"
        print(
            f"| {row.solution.name} | {passed} | {', '.join(verdict.failed)} | {'no: ' + found if found else 'yes'} |",
            flush=True,
        )
    return unexpected
