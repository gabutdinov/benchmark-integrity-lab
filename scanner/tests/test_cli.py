import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "benchmark_integrity", *args],
            capture_output=True,
            check=False,
            text=True,
        )

    def test_local_report_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "secret-input.jsonl"
            out = Path(tmp) / "report"
            p.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "question": "PRIVATE_QUESTION",
                                "choices": ["PRIVATE_ANSWER", "xx"],
                                "answer": 0,
                            }
                        ),
                        json.dumps(
                            {
                                "question": "q2",
                                "choices": ["a", "long answer"],
                                "answer": 1,
                            }
                        ),
                        "invalid json",
                        json.dumps(
                            {"question": "q3", "choices": ["a", "b"], "answer": None}
                        ),
                    ]
                )
            )
            r = self.run_cli(
                "audit",
                "--input",
                str(p),
                "--out",
                str(out),
                "--bootstrap",
                "50",
                "--title",
                "<script>unsafe</script>",
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads((out / "report.json").read_text())
            h = (out / "report.html").read_text()
            self.assertEqual(j["input_rows"], 4)
            self.assertEqual(j["n"], 2)
            self.assertEqual(j["excluded_rows"], 2)
            self.assertEqual(
                j["exclusions"], {"invalid_answer_index": 1, "malformed_json": 1}
            )
            self.assertEqual(j["metrics"]["longest"]["accuracy"], 1)
            self.assertIn("&lt;script&gt;unsafe&lt;/script&gt;", h)
            self.assertNotIn("<script>unsafe</script>", h)
            for text in [h, (out / "report.json").read_text()]:
                self.assertNotIn("PRIVATE_QUESTION", text)
                self.assertNotIn("PRIVATE_ANSWER", text)
                self.assertNotIn(tmp, text)
            self.assertEqual(len(j["source"]["sha256"]), 64)
            self.assertNotEqual(
                self.run_cli("audit", "--input", str(p), "--out", str(out)).returncode,
                0,
            )

    def test_no_eligible_rows_no_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.jsonl"
            f.write_text('{"question":"q","choices":["a","b"]}\n')
            out = Path(tmp) / "out"
            r = self.run_cli("audit", "--input", str(f), "--out", str(out))
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "report.json").exists())

    def test_hf_requires_full_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_cli(
                "audit",
                "--hf",
                "allenai/qasc",
                "--revision",
                "main",
                "--file",
                "data/validation.parquet",
                "--out",
                tmp,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("revision", r.stderr.lower())

    def test_help(self):
        r = self.run_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("audit", r.stdout)

    def test_label_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "q.jsonl"
            out = Path(tmp) / "report"
            f.write_text(
                json.dumps(
                    {
                        "prompt": "q",
                        "options": {"label": ["X", "Y"], "text": ["a", "bb"]},
                        "key": "Y",
                        "family": "f",
                    }
                )
                + "\n"
            )
            r = self.run_cli(
                "audit",
                "--input",
                str(f),
                "--out",
                str(out),
                "--question-field",
                "prompt",
                "--choices-field",
                "options",
                "--answer-field",
                "key",
                "--answer-type",
                "label",
                "--group-field",
                "family",
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads((out / "report.json").read_text())
            self.assertEqual(j["metrics"]["longest"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
