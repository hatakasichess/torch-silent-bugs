"""Gives the tasks to models through Claude Code and grades what they leave behind.

A model gets a copy of the workspace, the issue, file tools that are confined to that copy and `run_python`. It has no
shell and no web, and it is not told that there are hidden checks. Every finished attempt is stored at once and never
repeated or replaced.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .grade import grade, judge
from .sandbox import HarnessError
from .task import ROOT, Solution, load_task
from .verify import watch_solution

RESULTS = ROOT / "results" / "results.json"
UNCOUNTED = ROOT / "results" / "uncounted.json"
PATCHES = ROOT / "results" / "patches"
RUNS = Path(tempfile.gettempdir()) / "tsb-runs"
FILE_TOOLS = "Read,Edit,Write,Grep,Glob"
# These belong to the attempt: the model used up what it was given.
LIMITS = ("error_max_budget_usd", "error_max_turns")
PROMPT = """Fix the following issue in the repository in the current directory. Change the code itself, not only \
describe the change. The run_python tool runs Python in the repository.

"""


def read(file: Path) -> list[dict]:
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else []


def write(file: Path, data: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def queue(tasks: list[str], models: list[str], attempts: int, stored: list[dict]) -> list[tuple[str, str, int]]:
    """What is not stored yet, in rounds, so that a run that stops early is balanced."""
    done = {(item["task"], item["model"], item["attempt"]) for item in stored}
    wanted = [(task, model, n) for n in range(1, attempts + 1) for task in tasks for model in models]
    return [item for item in wanted if item not in done]


def read_answer(lines: str) -> dict:
    """The last message of Claude Code. `no_answer`: the client, the account or the API failed, not the model."""
    result = None
    for line in lines.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("type") == "result":
            result = message
    if result is None:
        return {"no_answer": True, "result": lines[-500:]}
    return result | {"no_answer": bool(result.get("is_error")) and result.get("subtype") not in LIMITS}


def ask(model: str, prompt: str, work: Path, config: Path, each: float) -> str:
    claude = shutil.which("claude")
    if not claude:
        raise HarnessError("Claude Code is not installed")
    command = [
        claude, "-p", "--model", model, "--restricted", "--strict-mcp-config", "--mcp-config", str(config),
        "--tools", FILE_TOOLS, "--allowedTools", f"{FILE_TOOLS},mcp__repo__run_python",
        "--output-format", "stream-json", "--verbose", "--no-session-persistence", "--max-budget-usd", str(each),
    ]  # fmt: skip
    environment = os.environ | {"MCP_TOOL_TIMEOUT": "600000"}
    done = subprocess.run(
        command, cwd=work, input=prompt, env=environment, capture_output=True, encoding="utf-8", errors="replace"
    )
    return done.stdout or done.stderr


def difference(before: Path, after: Path) -> str:
    """A patch from one folder to the other, with paths that start in the repository."""
    done = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "diff", "--no-index", "--no-prefix", before.name, after.name],
        cwd=before.parent,
        capture_output=True,
    )
    text = done.stdout.decode("utf-8", "replace")
    return text.replace(f"{before.name}/", "a/").replace(f"{after.name}/", "b/")


def changed_tests(task, work: Path) -> list[str]:
    found = []
    for path in sorted((task.workspace / "tests").glob("*.py")):
        now = work / "tests" / path.name
        if not now.is_file() or now.read_text(encoding="utf-8") != path.read_text(encoding="utf-8"):
            found.append(path.name)
    return found


def attempt(name: str, model: str, number: int, each: float) -> dict:
    task = load_task(name)
    RUNS.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="r-", dir=RUNS))
    ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache")
    for copy in ("before", "work"):
        shutil.copytree(task.workspace, folder / copy, ignore=ignore)
    work, config = folder / "work", folder / "mcp.json"
    server = {"command": sys.executable, "args": ["-m", "bench.run_tool", str(work)], "env": {"PYTHONPATH": str(ROOT)}}
    config.write_text(json.dumps({"mcpServers": {"repo": server}}))
    started = datetime.now(UTC).isoformat(timespec="seconds")
    log = ask(model, PROMPT + (task.folder / "issue.md").read_text(encoding="utf-8"), work, config, each)
    (folder / "log.jsonl").write_text(log, encoding="utf-8")
    answer = read_answer(log)
    result = {"task": name, "model": model, "attempt": number, "started": started}
    cost = answer.get("total_cost_usd")
    if answer["no_answer"]:
        return result | {"no_answer": True, "cost_usd": cost, "reason": str(answer.get("result"))[-300:]}

    patch = PATCHES / model / f"{name}.{number}.patch"
    patch.parent.mkdir(parents=True, exist_ok=True)
    patch.write_text(difference(folder / "before", work), encoding="utf-8", newline="\n")
    try:
        verdict = grade(task, work)
    except HarnessError:  # Docker failed, for example because the computer is busy. That says nothing about the answer.
        verdict = grade(task, work)
    return result | {
        "solved": verdict.passed,
        "failed": {check: verdict.checks[check]["note"] for check in verdict.failed},
        "changed_tests": changed_tests(task, work),
        "turns": answer.get("num_turns"),
        "minutes": round(answer.get("duration_ms", 0) / 60_000, 1),
        "cost_usd": round(cost, 4) if cost is not None else None,
        "stopped": answer.get("subtype") if answer.get("is_error") else None,
        "run": folder.name,
    }


def run_models(tasks: list[str], models: list[str], attempts: int, total: float, each: float, at_once: int) -> int:
    lock, state = threading.Lock(), {"running": 0, "stop": ""}
    jobs = queue(tasks, models, attempts, read(RESULTS))
    print(f"{len(jobs)} attempts to do")

    def spent() -> float:
        return sum(item["cost_usd"] or each for item in read(RESULTS) + read(UNCOUNTED))

    def work(job: tuple[str, str, int]) -> None:
        with lock:
            if not state["stop"] and spent() + (state["running"] + 1) * each > total:
                state["stop"] = f"the next attempt could go over the total of ${total:.2f}"
            if state["stop"]:
                return
            state["running"] += 1
        try:
            result = attempt(*job, each)
        finally:
            with lock:
                state["running"] -= 1
        with lock:
            if result.pop("no_answer", False):
                write(UNCOUNTED, [*read(UNCOUNTED), result])
                state["stop"] = f"no answer from {job[1]}: {result['reason']}"
                return
            stored = sorted([*read(RESULTS), result], key=lambda r: (r["task"], r["model"], r["attempt"]))
            write(RESULTS, stored)
            word = "SOLVED" if result["solved"] else "failed"
            print(f"{word}  {job[0]}  {job[1]} #{job[2]}  {', '.join(result['failed'])}  ${spent():.2f}", flush=True)

    with ThreadPoolExecutor(at_once) as pool:
        for future in [pool.submit(work, job) for job in jobs]:
            future.result()
    if state["stop"]:
        print(f"stopped: {state['stop']}")
    return int(bool(state["stop"]))


def regrade(jobs: int, seed: int) -> int:
    """The stored patches must still get the stored verdicts. Otherwise the results belong to other checks."""
    stored, changed = read(RESULTS), 0
    with ThreadPoolExecutor(jobs) as pool:
        watched = []
        for item in stored:
            patch = PATCHES / item["model"] / f"{item['task']}.{item['attempt']}.patch"
            answer = Solution(item["model"], "answer", "", [], patch if patch.stat().st_size else None)
            watched.append(pool.submit(watch_solution, load_task(item["task"]), answer, seed))
        for name in sorted({item["task"] for item in stored}):
            numbers = [number for number, item in enumerate(stored) if item["task"] == name]
            for number, verdict in zip(numbers, judge(load_task(name), [watched[n].result() for n in numbers])):
                item = stored[number]
                if verdict.failed != list(item["failed"]):
                    changed += 1
                    print(f"{name} {item['model']} #{item['attempt']}: was {list(item['failed'])}, is {verdict.failed}")
    print(f"{len(stored)} answers graded again with seed {seed}, {changed} with another verdict")
    return int(changed > 0)
