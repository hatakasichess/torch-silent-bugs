"""How far are the measured numbers from the limits? Grades every solution with several seeds.

For every limit it keeps the number that came closest to it, once among the solutions that must hold the limit and
once among the verdicts that failed because of it. A wide gap means that the verdict does not hang on luck."""

import json
import math
from concurrent.futures import ThreadPoolExecutor

from .task import ROOT, load_task
from .verify import problem, start

FILE = ROOT / "results" / "calibration.json"


def summarise(rows) -> dict:
    limits: dict[str, dict] = {}
    for row in rows:
        for name, check in row.verdict.result().checks.items():
            for item in check["measured"]:
                if item["side"] == "fact":
                    continue
                value = float(item["value"])
                entry = limits.setdefault(
                    f"{name}: {item['what']}",
                    {"limit": item["limit"], "side": item["side"], "holds": None, "broken": None},
                )
                key = "holds" if item["ok"] else "broken"
                # `max`: the holding value closest to the limit is the largest, the breaking one is the smallest.
                largest = item["ok"] == (item["side"] == "max")
                if math.isfinite(value) and (
                    entry[key] is None or (value > entry[key] if largest else value < entry[key])
                ):
                    entry[key] = value
    return {name: rounded(entry) for name, entry in sorted(limits.items())}


def rounded(entry: dict) -> dict:
    return {key: float(f"{value:.3g}") if isinstance(value, float) else value for key, value in entry.items()}


def calibrate(names: list[str], seeds: list[int], jobs: int) -> int:
    stored = json.loads(FILE.read_text(encoding="utf-8")) if FILE.is_file() else {}
    unexpected = 0
    for name in names:
        task = load_task(name)
        with ThreadPoolExecutor(jobs) as pool:
            rows = start([task], seeds, pool)
            summary = summarise(rows)
        wrong = [(row, problem(row.solution, row.verdict.result())) for row in rows]
        wrong = [(row, text) for row, text in wrong if text]
        unexpected += len(wrong)
        for row, text in wrong:
            print(f"{name}/{row.solution.name} seed {row.seed}: {text}")
        stored[name] = {"seeds": seeds, "verdicts": len(rows), "unexpected": len(wrong), "limits": summary}
        print(f"{name}: {len(rows)} verdicts, {len(wrong)} not as expected", flush=True)
        for limit, entry in summary.items():
            print(f"  {limit}\n    limit {entry['limit']}, holds {entry['holds']}, broken {entry['broken']}")
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8", newline="\n")
    return int(unexpected > 0)
