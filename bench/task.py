"""Reads a task folder and builds the workspace that a solution leaves behind."""

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .sandbox import HarnessError

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
KINDS = ("starter", "valid", "wrong", "cheat")


@dataclass
class Solution:
    name: str
    kind: str
    about: str
    fails: list[str] = field(default_factory=list)  # the checks that a wrong solution must fail, and no others
    patch: Path | None = None


@dataclass
class Task:
    folder: Path
    title: str
    bug: str
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    solutions: list[Solution]

    @property
    def name(self) -> str:
        return self.folder.name

    @property
    def workspace(self) -> Path:
        return self.folder / "workspace"

    @property
    def hidden(self) -> Path:
        return self.folder / "hidden"

    @property
    def checks(self) -> list[str]:
        return self.fail_to_pass + self.pass_to_pass


def load_task(name: str) -> Task:
    folder = TASKS / name
    if not (folder / "task.json").is_file():
        raise HarnessError(f"no task {name}")
    data = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    f2p, p2p = data["fail_to_pass"], data["pass_to_pass"]
    solutions = [Solution("(untouched)", "starter", "the code as the agent gets it", list(f2p))]
    for key, item in data["solutions"].items():
        patch = folder / "solutions" / f"{key}.patch"
        kind = item["kind"]
        if kind not in KINDS[1:] or not patch.is_file():
            raise HarnessError(f"{name}/{key}: unknown kind or no patch")
        if (kind == "valid") == bool(item.get("fails")) or set(item.get("fails", [])) - {*f2p, *p2p}:
            raise HarnessError(f"{name}/{key}: 'fails' must name checks, for all but valid solutions")
        solutions.append(Solution(key, kind, item["about"], item.get("fails", []), patch))
    known = {solution.patch.name for solution in solutions if solution.patch}
    if unknown := {path.name for path in (folder / "solutions").glob("*")} - known:
        raise HarnessError(f"{name}: not listed in task.json: {sorted(unknown)}")
    return Task(folder, data["title"], data["bug"], f2p, p2p, solutions)


def task_names() -> list[str]:
    return sorted(path.parent.name for path in TASKS.glob("*/task.json"))


def build(task: Task, solution: Solution, target: Path) -> None:
    """The starting code plus the patch."""
    shutil.copytree(task.workspace, target, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    if solution.patch:
        done = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(solution.patch)], cwd=target, capture_output=True, text=True
        )
        if done.returncode:
            raise HarnessError(f"{task.name}/{solution.name}: {done.stderr.strip()}")
