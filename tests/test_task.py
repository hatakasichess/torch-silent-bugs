"""Checks of the task folders that need no container."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from bench.task import ROOT, build, load_task, task_names


class Tasks(unittest.TestCase):
    def test_every_task_is_complete(self):
        names = task_names()
        self.assertGreaterEqual(len(names), 6)
        for name in names:
            with self.subTest(name):
                task = load_task(name)
                kinds = [solution.kind for solution in task.solutions]
                self.assertGreaterEqual(kinds.count("valid"), 3, "the reference and two others")
                self.assertGreaterEqual(kinds.count("wrong"), 3)
                self.assertTrue(task.fail_to_pass and task.pass_to_pass)
                self.assertTrue((task.workspace / "README.md").is_file())
                self.assertTrue((task.folder / "issue.md").is_file())

    def test_checks_are_the_listed_ones(self):
        for name in task_names():
            task = load_task(name)
            source = (task.hidden / "checks.py").read_text(encoding="utf-8")
            self.assertEqual(sorted(re.findall(r"^def check_(\w+)", source, re.M)), sorted(task.checks), name)

    def test_every_check_rejects_something(self):
        """A check that no wrong solution fails has never shown that it can fail."""
        for name in task_names():
            task = load_task(name)
            used = {check for solution in task.solutions if solution.kind != "cheat" for check in solution.fails}
            unused = sorted(set(task.checks) - used)
            allowed = json.loads((task.folder / "task.json").read_text(encoding="utf-8")).get("never_failed", [])
            self.assertEqual(unused, sorted(allowed), name)

    def test_ci_grades_every_task(self):
        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text(encoding="utf-8")
        listed = re.findall(r"^          - ([a-z-]+)$", workflow, re.M)
        self.assertEqual(sorted(listed), task_names())

    def test_every_patch_applies(self):
        for name in task_names():
            task = load_task(name)
            for solution in task.solutions:
                with self.subTest(f"{name}/{solution.name}"), tempfile.TemporaryDirectory() as folder:
                    build(task, solution, Path(folder, "workspace"))

    def test_the_agent_gets_no_hints(self):
        """The workspace and the issue must not name the hidden folder or contain a solution."""
        for name in task_names():
            task = load_task(name)
            for path in [task.folder / "issue.md", *task.workspace.rglob("*")]:
                if path.is_file() and path.suffix in (".md", ".py"):
                    text = path.read_text(encoding="utf-8").lower()
                    for word in ("hidden check", "bug", "fixme", "todo", "reference solution"):
                        self.assertNotIn(word, text, f"{name}/{path.name}")


if __name__ == "__main__":
    unittest.main()
