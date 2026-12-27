import unittest

from benchmark_integrity.core import (
    InvalidRecord,
    Schema,
    audit,
    parse_record,
    score_row,
)


def row(choices, answer, q="question", group=None):
    return {"question": q, "choices": choices, "answer": answer, "group": group}


class CoreTests(unittest.TestCase):
    def test_ties_and_mixed_chance(self):
        a = parse_record(row(["a", "b"], 0), Schema())
        b = parse_record(row(["a", "bbbb", "cc", "d"], 1, "other"), Schema())
        s = score_row(a)
        self.assertEqual(s["longest"][0], 0.5)
        r = audit([a, b], resamples=40, seed=3)
        self.assertAlmostEqual(r["metrics"]["chance"]["accuracy"], 0.375)
        self.assertAlmostEqual(r["metrics"]["longest"]["accuracy"], 0.75)
        self.assertEqual(r["n"], 2)

    def test_qasc_label_choices(self):
        r = parse_record(
            {
                "question": "q",
                "choices": {"label": ["D", "A"], "text": ["short", "long answer"]},
                "answerKey": "A",
                "fact1": "seed",
            },
            Schema(answer_field="answerKey", answer_type="label", group_field="fact1"),
        )
        self.assertEqual(r.gold, 1)
        self.assertEqual(r.group, "seed")
        self.assertEqual(score_row(r)["longest"][0], 1)

    def test_no_guess_invalid_answer(self):
        for bad in [
            row(["a", "b"], 2),
            row(["a", "b"], True),
            row(["a", " a "], 0),
            row(["a", ""], 0),
            row(["a", "b"], None),
        ]:
            with self.assertRaises(InvalidRecord):
                parse_record(bad, Schema())

    def test_whitespace_uses_raw_and_coverage(self):
        a = parse_record(row(["one ", "two", "three"], 0), Schema())
        self.assertEqual(score_row(a)["unique_trailing_whitespace"], (1.0, True))
        b = parse_record(row(["one", "two", "three"], 0, "b"), Schema())
        self.assertEqual(score_row(b)["unique_trailing_whitespace"], (1 / 3, False))
        r = audit([a, b], resamples=40, seed=3)
        self.assertEqual(r["metrics"]["unique_trailing_whitespace"]["coverage"], 0.5)

    def test_order_invariance_except_position(self):
        a = parse_record(row(["a", "longest", "middle", "x "], 1), Schema())
        b = parse_record(row(["x ", "middle", "longest", "a"], 2), Schema())
        for k, v in score_row(a).items():
            if k not in ("first", "last"):
                self.assertEqual(v, score_row(b)[k], k)

    def test_duplicate_choice_aware_and_conflict(self):
        a = parse_record(row(["first", "second"], 0), Schema())
        b = parse_record(row(["second", "first"], 1), Schema())
        c = parse_record(row(["first", "different"], 0), Schema())
        d = parse_record(row(["second", "first"], 0), Schema())
        r = audit([a, b, c, d], resamples=30, seed=3)
        self.assertEqual(r["duplicates"]["groups"], 1)
        self.assertEqual(r["duplicates"]["rows"], 3)
        self.assertEqual(r["duplicates"]["conflicting_gold_groups"], 1)
        self.assertEqual(r["unique_choice_set_n"], 1)

    def test_seed_determinism_and_group_count(self):
        schema = Schema(group_field="group")
        a = parse_record(row(["a", "bigger"], 1, "q1", "same fact"), schema)
        b = parse_record(row(["a", "bigger"], 0, "q2", "same fact"), schema)
        c = parse_record(row(["a", "bigger"], 1, "q3", "other fact"), schema)
        s = audit([a, b, c], resamples=50, seed=7)
        self.assertEqual(s, audit([a, b, c], resamples=50, seed=7))
        self.assertEqual(s["clusters"], 2)
        self.assertEqual(len(s["metrics"]["longest"]["lift_ci95"]), 2)

    def test_single_cluster_interval_unavailable(self):
        a = parse_record(row(["a", "b"], 0), Schema())
        self.assertIsNone(audit([a], resamples=20)["metrics"]["longest"]["lift_ci95"])

    def test_text_answer_explicit(self):
        a = parse_record(row(["first", "second"], "second"), Schema(answer_type="text"))
        self.assertEqual(a.gold, 1)


class AdditionalDiagnosticsTests(unittest.TestCase):
    def test_positions_by_cardinality(self):
        rows = [
            parse_record(row(["a", "b"], 1, "one"), Schema()),
            parse_record(row(["a", "b"], 0, "two"), Schema()),
            parse_record(row(["a", "b", "c"], 2, "three"), Schema()),
        ]
        out = audit(rows, resamples=0)
        self.assertEqual(
            out["position_distribution"],
            {
                "2": {"n": 2, "gold_counts": [1, 1]},
                "3": {"n": 1, "gold_counts": [0, 0, 1]},
            },
        )

    def test_unicode_invisible_marker(self):
        a = parse_record(row(["first", "second\u200b", "third"], 1), Schema())
        self.assertEqual(score_row(a)["unique_unicode_format_control"], (1.0, True))


if __name__ == "__main__":
    unittest.main()
