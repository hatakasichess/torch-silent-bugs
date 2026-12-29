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


def grade(task: Task, workspace: Path, seed: int = SEED) -> Verdict:
    with tempfile.TemporaryDirectory(prefix="torch-silent-bugs-") as temporary:
        root = Path(temporary)
        work, probe, judge, observations = root / "work", root / "probe", root / "judge", root / "observations"
        collect(workspace, work)
        # The submission runs next to the probes and the inputs. The checks are not in its container.
        copy(task.hidden, probe, ["cases.py", "probes.py"])
        copy(task.hidden, judge, ["cases.py", "checks.py"])
        observations.mkdir()
        bench = root / "bench"
        copy(CONTAINER, bench, ["probe.py", "wire.py"])
        copy(CONTAINER, judge, ["judge.py", "wire.py", "measure.py"])
        make_readable(root)
        env = {"SEED": str(seed)}
        watched = sandbox.run(
            ["python", "/bench/probe.py"], {work: "/work", probe: "/task", bench: "/bench"}, "/tmp", 180, env
        )
        log = watched.stderr[-4000:]
        if watched.timed_out or watched.flooded:
            note = "timeout" if watched.timed_out else "too much output"
            return Verdict(False, {name: {"passed": False, "note": note, "measured": []} for name in task.checks}, log)

        file = observations / "observations.jsonl"
        file.write_text(watched.stdout, encoding="utf-8", newline="\n")
        make_readable(root)
        judged = sandbox.run(
            ["python", "/task/judge.py"], {judge: "/task", observations: "/observations"}, "/tmp", 180, env
        )
    if judged.timed_out or judged.flooded or judged.exit_code:
        raise HarnessError(f"{task.name}: the judge did not finish: {judged.stderr[-2000:]}")
    found = json.loads(judged.stdout)
    if set(found) != set(task.checks):
        raise HarnessError(f"{task.name}: task.json and checks.py differ: {sorted(set(found) ^ set(task.checks))}")
    checks = {name: found[name] for name in task.checks}
    return Verdict(all(check["passed"] for check in checks.values()), checks, log)


def copy(source: Path, target: Path, names: list[str]) -> None:
    target.mkdir(exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, target / name)
