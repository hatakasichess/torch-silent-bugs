import unittest
from unittest import mock

from bench import report


class Report(unittest.TestCase):
    def test_range_of_a_perfect_result(self):
        low, high = report.wilson(16, 16)
        self.assertAlmostEqual(low, 0.806, places=3)
        self.assertAlmostEqual(high, 1.0)

    def test_results_table_counts_attempts(self):
        rows = [
            {"task": "a", "model": "x", "solved": solved, "cost_usd": cost, "minutes": 1.0}
            for solved, cost in ((True, 0.1), (False, 0.3))
        ]
        with mock.patch.object(report, "task_names", return_value=["a", "b"]):
            table = report.results_table(rows)
        self.assertIn("| a | 1 of 2 |", table)
        self.assertIn("| b | not run |", table)
        self.assertIn("| **All** | **1 of 2** |", table)
        self.assertIn("$0.200", table)

    def test_the_readme_matches_the_stored_results(self):
        text = report.README.read_text(encoding="utf-8")
        self.assertEqual(report.fill(text), text)


if __name__ == "__main__":
    unittest.main()
