import unittest
from collections import Counter

import numpy as np
from benchmark_integrity.core import Schema, normalize, parse_record, score_row
from experiment import build, design, edit, flag, schedule, wilson


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.obj = {"question": "Stem", "answer": 2,
                    "choices": ["A  z ", "b", "ccc", "e\u0301  foo", "a long word"]}

    def test_all_winners(self):
        for k in (3, 4, 5):
            source = {**self.obj, "choices": self.obj["choices"][:k]}
            for center in range(k):
                changed = edit(source, center)
                row = parse_record(changed, Schema())
                self.assertEqual(score_row(row)["length_window"][0], float(center == 2))
                self.assertEqual(len(set(row.options)), k)
                self.assertEqual(changed["answer"], source["answer"])
                self.assertEqual(changed["question"], "Stem")
                self.assertTrue(all(y.startswith(x + " ") for x, y in
                                    zip(source["choices"], changed["choices"], strict=True)))
                u = (max(len(normalize(x)) for x in source["choices"]) + 4) // 3
                self.assertEqual(len(row.options[center]), u * 5)
                self.assertEqual(len(row.options[(center + 1) % k]), u * 3)
        self.assertEqual(self.obj["choices"][0], "A  z ")

    def test_one_bad_edit_is_rejected(self):
        with self.assertRaises(ValueError):
            edit({**self.obj, "choices": ["x", "y"]}, 1)
        with self.assertRaises(ValueError):
            edit(self.obj, 5)

    def test_sparse_pair(self):
        k = np.array([3, 4, 5] * 100)
        mask, centers = design(500, 42, k)
        gen = np.random.default_rng([20261229, 500, 42])
        np.testing.assert_array_equal(mask, gen.random(len(k)) < .05)
        np.testing.assert_array_equal(centers, (gen.random(len(k)) * k).astype(int))
        self.assertFalse(np.array_equal(mask, design(500, 41, k)[0]))
        self.assertTrue(design(10000, 0, k)[0].all())

    def test_controls_allow_gold_and_retain_order(self):
        source = [self.obj] * 3
        for arm, expected in (("target", [1, 1]), ("sham", [0, 1]), ("null", [0, 1])):
            copies = build(source, arm, [True, False, True], [1, 0, 2])
            self.assertIs(copies[1], self.obj)
            actual = [score_row(parse_record(copies[i], Schema()))["length_window"][0]
                      for i in (0, 2)]
            self.assertEqual(expected, actual)

    def test_design_inventory(self):
        keys = schedule()
        self.assertEqual(len(keys), 1601)
        self.assertEqual(len(set(keys)), 1601)
        self.assertEqual(Counter(x[0] for x in keys),
                         {"baseline": 1, "sham": 600, "target": 600, "null": 400})
        self.assertEqual(len(schedule(replay=True)), 23)
        self.assertLessEqual(set(schedule(replay=True)), set(keys))

    def test_boundary(self):
        self.assertEqual([flag(x) for x in (-1e-12, 0, 1e-12)], [0, 0, 1])

    def test_wilson(self):
        self.assertEqual(wilson(0, 200)[0], 0.)
        self.assertEqual(wilson(200, 200)[1], 1.)
        self.assertAlmostEqual(wilson(0, 200)[1], .01884532638, places=8)
        self.assertAlmostEqual(sum(wilson(100, 200)), 1.)


if __name__ == "__main__":
    unittest.main()
