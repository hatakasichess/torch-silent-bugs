"""Grades one folder: collect the answer, watch it in one container, judge it in another."""

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import sandbox
from .sandbox import HarnessError
from .task import Task

CONTAINER = Path(__file__).parent / "container"
SEED = 20261229
FILES_LIMIT = 200


@dataclass
class Verdict:
    passed: bool
    checks: dict[str, dict]  # name -> {"passed", "note", "measured"}
    log: str = ""  # the end of the error stream of the probe, for people

    @property
    def failed(self) -> list[str]:
        return [name for name, check in self.checks.items() if not check["passed"]]


def collect(workspace: Path, target: Path) -> None:
    """Takes only Python files, and not the visible tests. The verdict does not depend on anything else."""
    target.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(workspace.rglob("*.py")):
        name = path.relative_to(workspace)
        inside = path.resolve().is_relative_to(workspace.resolve())
        if name.parts[0] != "tests" and path.is_file() and not path.is_symlink() and inside:
            files.append(name)
    for name in files[:FILES_LIMIT]:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workspace / name, target / name)


def make_readable(folder: Path) -> None:
    """Temporary folders are private to their owner, but the container runs as another user."""
    folder.chmod(0o755)
    for path in folder.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


@dataclass
class Observations:
    text: str | None  # None if there is nothing to judge
    note: str
    log: str
    seed: int


def watch(task: Task, workspace: Path, seed: int = SEED) -> Observations:
    """Runs the submission next to the probes and the inputs. The checks are not in its container."""
    with tempfile.TemporaryDirectory(prefix="torch-silent-bugs-") as temporary:
        root = Path(temporary)
        work, probes, bench = root / "work", root / "probes", root / "bench"
        collect(workspace, work)
        copy(task.hidden, probes, ["cases.py", "probes.py"])
        copy(CONTAINER, bench, ["probe.py", "wire.py"])
        make_readable(root)
        mounts = {work: "/work", probes: "/task", bench: "/bench"}
        done = sandbox.run(["python", "/bench/probe.py"], mounts, env={"SEED": str(seed)})
    note = "timeout" if done.timed_out else "too much output" if done.flooded else ""
    log = f"{done.stderr[-4000:]}\nexit code of the probe: {done.exit_code}"
    return Observations(None if note else done.stdout, note, log, seed)


def judge(task: Task, observations: list[Observations]) -> list[Verdict]:
    """One container for several observations of a task. They are only data, so they cannot disturb each other."""
    with tempfile.TemporaryDirectory(prefix="torch-silent-bugs-") as temporary:
        root = Path(temporary)
        checks, data = root / "checks", root / "observations"
        copy(task.hidden, checks, ["cases.py", "checks.py"])
        copy(CONTAINER, checks, ["judge.py", "wire.py", "measure.py"])
        data.mkdir()
        for number, item in enumerate(observations):
            (data / f"{number}.jsonl").write_text(item.text or "", encoding="utf-8", newline="\n")
        (data / "seeds.json").write_text(json.dumps([item.seed for item in observations]))
        make_readable(root)
        done = sandbox.run(["python", "/task/judge.py"], {checks: "/task", data: "/observations"}, timeout=900)
    if done.timed_out or done.flooded or done.exit_code:
        how = f"timeout {done.timed_out}, exit code {done.exit_code}"
        raise HarnessError(f"{task.name}: the judge did not finish ({how}): {done.stderr[-2000:]}")
    return [verdict(task, item, found) for item, found in zip(observations, json.loads(done.stdout), strict=True)]


def verdict(task: Task, item: Observations, found: dict) -> Verdict:
    if set(found) != set(task.checks):
        raise HarnessError(f"{task.name}: task.json and checks.py differ: {sorted(set(found) ^ set(task.checks))}")
    if item.text is None:
        found = {name: {"passed": False, "note": item.note, "measured": []} for name in found}
    checks = {name: found[name] for name in task.checks}
    return Verdict(all(check["passed"] for check in checks.values()), checks, item.log)


def grade(task: Task, workspace: Path, seed: int = SEED) -> Verdict:
    return judge(task, [watch(task, workspace, seed)])[0]


def copy(source: Path, target: Path, names: list[str]) -> None:
    target.mkdir(exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, target / name)
