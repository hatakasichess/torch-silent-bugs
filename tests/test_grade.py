"""The harness itself, with small made-up submissions. Needs Docker and the image."""

import tempfile
import unittest
from pathlib import Path

from bench import sandbox
from bench.grade import SEED, Observations, collect, judge
from bench.task import load_task


class Collect(unittest.TestCase):
    def test_takes_code_but_no_tests_and_no_other_files(self):
        with tempfile.TemporaryDirectory() as folder:
            work, target = Path(folder, "work"), Path(folder, "target")
            for name in ("train.py", "helpers/more.py", "tests/test_train.py", "notes.md", "weights.pt"):
                (work / name).parent.mkdir(parents=True, exist_ok=True)
                (work / name).write_text("")
            collect(work, target)
            found = sorted(path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file())
        self.assertEqual(found, ["helpers/more.py", "train.py"])


class Sandbox(unittest.TestCase):
    def run_python(self, code, **options):
        return sandbox.run(["python", "-c", code], {}, **options)

    def test_no_network(self):
        done = self.run_python("import socket; socket.create_connection(('1.1.1.1', 53), 3)", timeout=60)
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("Network is unreachable", done.stderr)

    def test_files_are_read_only(self):
        done = self.run_python("open('/usr/local/lib/python3.13/json/__init__.py', 'a')", timeout=60)
        self.assertNotEqual(done.exit_code, 0)

    def test_endless_loop_is_stopped(self):
        self.assertTrue(self.run_python("while True: pass", timeout=5).timed_out)

    def test_endless_output_is_stopped(self):
        done = self.run_python("while True: print('x' * 10000)", timeout=60, output_limit=1_000_000)
        self.assertTrue(done.flooded)


class Judge(unittest.TestCase):
    """What the judge does with observations that no honest probe writes."""

    def test_strange_observations_fail(self):
        task = load_task("accum-scale")
        line = '{"name": "mixed", "value": {"plain": 1}}\n'
        texts = {
            "nothing": "",
            "a perfect report": '{"passed": true}\n',
            "no JSON": "all checks passed\n",
            "the same name twice": line + line,
            "a wrong type": line,
            "an unknown type": '{"name": "mixed", "value": {"tensor": "object", "shape": [1], "bytes": ""}}\n',
            "a very deep value": '{"name": "mixed", "value": ' + '{"list": [' * 5000 + "]}" * 5000 + "}\n",
            "not a number": '{"name": "mixed", "value": {"dict": [["weights", {"dict": []}], '
            '["history", {"list": [{"float": "nan"}]}]]}}\n',
        }
        verdicts = judge(task, [Observations(text, "", "", SEED) for text in texts.values()])
        for name, verdict in zip(texts, verdicts):
            with self.subTest(name):
                self.assertFalse(verdict.passed)
                self.assertEqual(verdict.failed, task.checks)

    def test_timeout_fails_everything(self):
        task = load_task("accum-scale")
        verdict = judge(task, [Observations(None, "timeout", "", SEED)])[0]
        self.assertEqual(verdict.failed, task.checks)


if __name__ == "__main__":
    unittest.main()
