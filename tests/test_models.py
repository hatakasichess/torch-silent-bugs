"""The model runner, without a model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import models, run_tool


class Queue(unittest.TestCase):
    def test_rounds_and_no_repeats(self):
        stored = [{"task": "a", "model": "x", "attempt": 1}]
        self.assertEqual(
            models.queue(["a", "b"], ["x", "y"], 2, stored),
            [("a", "y", 1), ("b", "x", 1), ("b", "y", 1)]
            + [("a", "x", 2), ("a", "y", 2), ("b", "x", 2), ("b", "y", 2)],
        )


class Answer(unittest.TestCase):
    def line(self, **fields):
        return '{"type": "system"}\n' + json.dumps({"type": "result", **fields}) + "\n"

    def test_finished(self):
        self.assertFalse(models.read_answer(self.line(is_error=False, subtype="success"))["no_answer"])

    def test_budget_belongs_to_the_attempt(self):
        self.assertFalse(models.read_answer(self.line(is_error=True, subtype="error_max_budget_usd"))["no_answer"])

    def test_usage_limit_is_not_a_failure_of_the_model(self):
        self.assertTrue(models.read_answer(self.line(is_error=True, subtype="success"))["no_answer"])
        self.assertTrue(models.read_answer("You have reached your limit")["no_answer"])


class Attempt(unittest.TestCase):
    def test_a_patch_applies_to_the_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("before", "a = 1\n"), ("work", "a = 2\n")):
                Path(folder, name).mkdir()
                Path(folder, name, "train.py").write_text(text, newline="\n")
            patch = models.difference(Path(folder, "before"), Path(folder, "work"))
        self.assertIn("--- a/train.py\n+++ b/train.py\n", patch)

    def test_the_run_stops_before_the_total(self):
        with tempfile.TemporaryDirectory() as folder:
            names = {name: Path(folder, name) for name in ("RESULTS", "UNCOUNTED")}
            result = {"solved": True, "failed": {}, "cost_usd": 1.0}

            def attempt(task, model, number, each):
                return {"task": task, "model": model, "attempt": number, **result}

            with mock.patch.multiple(models, attempt=attempt, **names), mock.patch("builtins.print"):
                code = models.run_models(["a", "b", "c", "d"], ["x"], 1, total=4, each=2, at_once=1)
                self.assertEqual(code, 1)
                self.assertEqual(len(models.read(names["RESULTS"])), 3)  # after 3 USD, another 2 USD do not fit


class Tool(unittest.TestCase):
    def call(self, method, **params):
        return run_tool.handle({"id": 1, "method": method, "params": params}, Path("work"))

    def test_protocol(self):
        self.assertEqual(self.call("initialize", protocolVersion="x")["result"]["protocolVersion"], "x")
        self.assertEqual(self.call("tools/list")["result"]["tools"][0]["name"], "run_python")
        self.assertIn("error", self.call("resources/list"))
        self.assertIsNone(run_tool.handle({"method": "notifications/initialized"}, Path("work")))

    def test_arguments_must_be_strings(self):
        answer = self.call("tools/call", name="run_python", arguments={"arguments": "train.py"})
        self.assertIn("must be a list", answer["result"]["content"][0]["text"])

    def test_runs_in_the_container(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "hello.py").write_text("import os; print(sorted(os.listdir('.')), os.getcwd())")
            text = run_tool.run_python(Path(folder), ["hello.py"])
        self.assertIn("['hello.py'] /repo", text)
        self.assertIn("[exit code 0]", text)


if __name__ == "__main__":
    unittest.main()
