"""Synthetic tests for trial aggregation and replay failure handling."""
import unittest

from experiment import schedule
from summarize import check_parity, summarize


def fixture():
    records = {}
    for a, b, i in schedule():
        sign = 1 if (a == "target" and i % 2 == 0) else -1
        records[(a, b, i)] = dict(arm=a, bp=str(b), rep=str(i), chance="0.25", n="2376",
                                  accuracy=str(0.25 + 0.02 * sign), lift=str(0.02 * sign),
                                  lo=str(0.01 * sign), detected=str(int(sign > 0)),
                                  edited="2376" if a == "null" else str(i))
    return records


class AnalysisTests(unittest.TestCase):
    def test_pairing_and_denominators(self):
        rows = fixture()
        result = summarize(rows)
        self.assertEqual(len(result), 7)
        self.assertEqual(result[0]["flags"], 100)
        self.assertAlmostEqual(result[0]["paired_lift_gap"], 0.02)
        self.assertAlmostEqual(result[0]["paired_flag_rate_gap"], 0.5)
        self.assertEqual(result[-1]["trials"], 400)
        self.assertEqual(result[-1]["mean_fraction"], 1.)
        self.assertEqual(result[-1]["expected_lift"], 0.)
        rows["sham", 100, 3]["edited"] = "1"
        with self.assertRaisesRegex(ValueError, "Mismatched masks"):
            summarize(rows)

    def test_replay_failure(self):
        rows = fixture()
        checks = [dict(**rows[key], excluded=0, lm_eval="0.4.13", scanner="0.1.1",
                       adapter="0.1.0", split="test", profile="arc_easy")
                  for key in schedule(replay=True)]
        for r in checks:
            r["bp"], r["rep"] = int(r["bp"]), int(r["rep"])
        check_parity(rows, checks)
        checks[-1]["excluded"] = 1
        with self.assertRaisesRegex(ValueError, "Adapter mismatch"):
            check_parity(rows, checks)
        with self.assertRaisesRegex(ValueError, "inventory"):
            check_parity(rows, checks[:-1])
