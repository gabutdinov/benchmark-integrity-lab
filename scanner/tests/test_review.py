"""Regression checks on synthetic data. No network or real benchmark rows."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark_integrity.cli import main
from benchmark_integrity.core import Schema, audit, parse_record, score_row
from benchmark_integrity.source import PRESETS, hf_url


def item(group, gold=0, choices=("a", "bbb")):
    return parse_record(
        {"question": "synthetic", "choices": choices, "answer": gold, "key": group},
        Schema(group_field="key"),
    )


class Methods(unittest.TestCase):
    def test_exact_group_ids(self):
        rows = [item(x) for x in ("A", "a", " a", 1, "1")]
        self.assertEqual(audit(rows, 0)["clusters"], 5)

    def test_group_count_and_bootstrap_agree_on_nul(self):
        out = audit([item("a"), item("a\0", 1)], 100)
        self.assertEqual(out["clusters"], 2)
        self.assertEqual(out["metrics"]["first"]["lift_ci95"], [-0.5, 0.5])

    def test_unequal_clusters_retain_item_weights(self):
        rows = [item("b", 0, ("a", "b", "c", "d"))] * 4 + [item("a", 1), item("c", 0)]
        rng = np.random.default_rng(41)
        diffs = {"a": [-0.5], "b": [0.75] * 4, "c": [0.5]}
        draws = [
            np.mean([d for key in rng.choice(list(diffs), 3) for d in diffs[key]])
            for _ in range(431)
        ]
        out = audit(rows, 431, 41)["metrics"]["first"]
        self.assertAlmostEqual(out["lift"], 0.5)
        np.testing.assert_allclose(out["lift_ci95"], np.percentile(draws, [2.5, 97.5]))

    def test_coverage_baseline_uses_covered_rows(self):
        out = audit([item(0), item(1, 0, ("X", "y", "z", "w"))], 0)["metrics"][
            "unique_uppercase"
        ]
        self.assertEqual(out["covered_chance"], 0.25)
        self.assertEqual(out["covered_accuracy"], 1)
        self.assertEqual(out["lift"], 0.375)

    def test_asymmetric_inclusive_window_and_word_cutoff(self):
        # Lengths 2,4,6. Only 4 can cover both others.
        self.assertEqual(
            score_row(item(1, 1, ("ab", "abcd", "abcdef")))["length_window"][0], 1.0
        )
        # Both lengths 7, one word vs four. Only the three-word option fits both others.
        scores = score_row(item(2, 0, ("abcdefg", "a b c d", "a b c")))
        self.assertEqual(scores["length_window"][0], 1 / 3)
        self.assertEqual(scores["length_word_window"][0], 0.0)

    def test_no_bootstrap_claim_with_one_group(self):
        out = audit([item("only")], 2000)
        self.assertEqual(out["resamples"], 0)
        self.assertEqual(out["requested_resamples"], 2000)

    def test_no_unique_subset(self):
        r = audit([item("x"), item("x")], 0)
        self.assertEqual(r["unique_choice_set_n"], 0)
        self.assertIsNone(r["metrics"]["first"]["unique_choice_set_accuracy"])


class Interface(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "personal-name.jsonl"
        self.out = Path(temp.name) / "out"
        self.path.write_text(
            '{"question":"SENSITIVE_Q","choices":["SENSITIVE_A","bb"],"answer":1,"id":"SENSITIVE_ID"}\n',
            encoding="utf8",
        )

    def run_args(self, *args):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            try:
                code = main(["audit", *map(str, args), "--out", str(self.out)])
            except SystemExit as e:
                code = e.code
        return code, err.getvalue()

    def test_default_title_and_metadata_are_private(self):
        self.assertEqual(
            self.run_args("--input", self.path, "--group-field", "id")[0], 0
        )
        for ext in ["html", "json"]:
            doc = (self.out / ("report." + ext)).read_text(encoding="utf8")
            for s in ["personal-name", "SENSITIVE_", str(self.path.parent)]:
                self.assertFalse(s in doc)

    def test_version_and_interval_status_in_html(self):
        self.assertEqual(self.run_args("--input", self.path)[0], 0)
        data = json.loads((self.out / "report.json").read_text())
        html = (self.out / "report.html").read_text(encoding="utf8")
        self.assertTrue(data["version"] in html)
        self.assertTrue("fewer than two" in html.lower())

    def test_explicit_sha_cannot_replace_preset_pin(self):
        def copy(url, path):
            path.write_bytes(self.path.read_bytes())

        with patch("benchmark_integrity.cli.download", side_effect=copy) as fetch:
            code, err = self.run_args(
                "--preset",
                "qasc-validation",
                "--sha256",
                hashlib.sha256(self.path.read_bytes()).hexdigest(),
            )
        self.assertEqual(code, 2)
        self.assertIn("SHA-256", err)
        fetch.assert_not_called()

    def test_all_preset_digests(self):
        self.assertEqual(len(PRESETS), 7)
        for preset in PRESETS.values():
            self.assertRegex(preset["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(
                hf_url(preset["repo"], preset["revision"], preset["file"]).startswith(
                    "https://huggingface.co/datasets/"
                )
            )

    def test_invalid_hash_rejected_before_download(self):
        with patch("benchmark_integrity.cli.download") as fetch:
            code, err = self.run_args(
                "--hf",
                "a/b",
                "--revision",
                "1" * 40,
                "--file",
                "a.jsonl",
                "--sha256",
                "wrong",
            )
        self.assertEqual(code, 2)
        self.assertIn("SHA-256", err)
        fetch.assert_not_called()

    def test_duplicate_json_keys_are_ambiguous(self):
        with self.path.open("a") as fd:
            fd.write('{"question":"q","choices":["a","b"],"answer":0,"answer":1}\n')
        self.assertEqual(self.run_args("--input", self.path)[0], 0)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["exclusions"], {"duplicate_json_key": 1})

    def test_wrong_schema_gives_actionable_error(self):
        code, err = self.run_args("--input", self.path, "--answer-field", "missing")
        self.assertEqual(code, 2)
        self.assertIn("missing_field", err)
        self.assertIn("--answer-field", err)
        self.assertNotIn("SENSITIVE_", err)
        self.assertFalse(self.out.exists())

    def test_dotted_paths_and_text(self):
        self.path.write_text(
            json.dumps({"data": {"q": "test", "a": ["e\u0301", "b"], "gold": "é"}})
        )
        code, err = self.run_args(
            "--input",
            self.path,
            "--question-field",
            "data.q",
            "--choices-field",
            "data.a",
            "--answer-field",
            "data.gold",
            "--answer-type",
            "text",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads((self.out / "report.json").read_text())["metrics"]["first"][
                "accuracy"
            ],
            1,
        )

    def test_small_resample_warning(self):
        with self.path.open("a") as fd:
            fd.write('{"question":"q","choices":["a","b"],"answer":0}\n')
        self.assertEqual(self.run_args("--input", self.path, "--bootstrap", "1")[0], 0)
        data = json.loads((self.out / "report.json").read_text())
        html = (self.out / "report.html").read_text(encoding="utf8")
        self.assertTrue(any("unstable" in item for item in data["warnings"]))
        self.assertTrue("unstable" in html)

    def test_no_partial_output_if_target_is_a_broken_symlink(self):
        self.out.mkdir()
        target = self.out / "report.html"
        try:
            target.symlink_to(self.out / "missing")
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links unavailable")
        code, _err = self.run_args("--input", self.path)
        self.assertEqual(code, 2)
        self.assertFalse((self.out / "report.json").exists())
        self.assertTrue(target.is_symlink())

    def test_bad_hash_no_report(self):
        code, err = self.run_args("--input", self.path, "--sha256", "0" * 64)
        self.assertEqual(code, 2)
        self.assertIn("mismatch", err)
        self.assertFalse(self.out.exists())
