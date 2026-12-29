"""Writes the tables of the README from the stored results, so that the text and the data cannot differ."""

import json
import math
import re

from . import calibrate, models
from .task import ROOT, load_task, task_names

README = ROOT / "README.md"


def wilson(solved: int, attempts: int) -> tuple[float, float]:
    """The 95% range of a pass rate."""
    z, rate = 1.96, solved / attempts
    middle = rate + z * z / (2 * attempts)
    spread = z * math.sqrt(rate * (1 - rate) / attempts + z * z / (4 * attempts**2))
    return (middle - spread) / (1 + z * z / attempts), (middle + spread) / (1 + z * z / attempts)


def tasks_table() -> str:
    lines = ["| Task | What is wrong in the code | Checks | Valid | Wrong | Cheats |", "|---|---|---|---|---|---|"]
    for name in task_names():
        task = load_task(name)
        count = [sum(solution.kind == kind for solution in task.solutions) for kind in ("valid", "wrong", "cheat")]
        checks = f"{len(task.fail_to_pass)} + {len(task.pass_to_pass)}"
        lines.append(f"| [{name}](tasks/{name}/issue.md) | {task.bug} | {checks} | {' | '.join(map(str, count))} |")
    return "\n".join(lines)


def results_table(results: list[dict]) -> str:
    names = sorted({item["model"] for item in results})
    lines = [f"| Task | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]

    def cell(items: list[dict]) -> str:
        return f"{sum(item['solved'] for item in items)} of {len(items)}" if items else "not run"

    for task in task_names():
        cells = [cell([r for r in results if r["task"] == task and r["model"] == name]) for name in names]
        lines.append(f"| {task} | {' | '.join(cells)} |")
    totals, ranges, costs, times = [], [], [], []
    for name in names:
        items = [item for item in results if item["model"] == name]
        low, high = wilson(sum(item["solved"] for item in items), len(items))
        totals.append(f"**{cell(items)}**")
        ranges.append(f"{100 * low:.0f}–{100 * high:.0f}%")
        costs.append(f"${sum(item['cost_usd'] or 0 for item in items) / len(items):.3f}")
        times.append(f"{sum(item['minutes'] for item in items) / len(items):.1f}")
    lines.append(f"| **All** | {' | '.join(totals)} |")
    lines.append(f"| 95% range of the pass rate | {' | '.join(ranges)} |")
    lines.append(f"| Mean cost of an attempt | {' | '.join(costs)} |")
    lines.append(f"| Mean minutes of an attempt | {' | '.join(times)} |")
    return "\n".join(lines)


def calibration_table(stored: dict) -> str:
    """The smallest gap of every task: the limit, the closest number that holds it, the closest that breaks it."""
    lines = [
        "| Task | Verdicts | Not as expected | Tightest limit | Limit | Closest that holds | Closest that breaks |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entry in stored.items():
        # Counts have a limit that is exact, so a distance to it says nothing.
        limits = {
            key: item
            for key, item in entry["limits"].items()
            if item["broken"] is not None and item["holds"] is not None and 0 < item["limit"] < 1
        }

        def room(item: dict) -> float:
            return min(item["limit"] / max(item["holds"], 1e-300), item["broken"] / item["limit"])

        key = min(limits, key=lambda key: room(limits[key]))
        item = limits[key]
        row = [name, entry["verdicts"], entry["unexpected"], f"`{key.split(':')[0]}`"]
        row += [f"{item[part]:g}" for part in ("limit", "holds", "broken")]
        lines.append(f"| {' | '.join(map(str, row))} |")
    return "\n".join(lines)


def fill(text: str) -> str:
    tables = {
        "tasks": tasks_table(),
        "results": results_table(models.read(models.RESULTS)),
        "calibration": calibration_table(json.loads(calibrate.FILE.read_text(encoding="utf-8"))),
    }
    for name, table in tables.items():
        pattern = re.compile(f"(<!-- {name} -->\n).*?(<!-- end -->)", re.S)
        text, count = pattern.subn(lambda found, table=table: found[1] + table + "\n" + found[2], text)
        if count != 1:
            raise ValueError(f"README.md needs one block {name}")
    return text


def report(check: bool) -> int:
    old = README.read_text(encoding="utf-8")
    new = fill(old)
    if check:
        print("the README matches the results" if old == new else "run: python -m bench report")
        return int(old != new)
    README.write_text(new, encoding="utf-8", newline="\n")
    return 0
