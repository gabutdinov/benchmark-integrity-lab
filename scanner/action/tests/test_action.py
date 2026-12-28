"""Exercise the runner entry point against real, synthetic two-parent Git merges."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ACTION = Path(__file__).resolve().parents[1]
SECRET = "DO_NOT_DISPLAY"
PATH = "data/private " + SECRET + " — café.jsonl"


def rows(n=40):
    return [
        {
            "question": SECRET + str(i),
            "choices": ["blue", "green", "purple", "white"],
            "answer": i % 4,
        }
        for i in range(n)
    ]


def lines(n=40, bad=0):
    return "".join(json.dumps(r) + "\n" for r in rows(n)) + (SECRET + "\n") * bad


class Merge(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = self.root / "bis-pr"
        self.repo.mkdir()
        self.temp = self.root / "temp"
        self.temp.mkdir()
        self.env = dict(
            os.environ,
            GITHUB_WORKSPACE=str(self.root),
            RUNNER_TEMP=str(self.temp),
            GITHUB_EVENT_NAME="pull_request",
            GITHUB_REF="refs/pull/7/merge",
            GITHUB_EVENT_PATH=str(self.root / "event.json"),
            GITHUB_OUTPUT=str(self.root / "output"),
            GITHUB_STEP_SUMMARY=str(self.root / "summary"),
            GITHUB_ACTION_PATH=str(ACTION),
            GIT_AUTHOR_NAME="fixture",
            GIT_AUTHOR_EMAIL="fixture@example.invalid",
            GIT_COMMITTER_NAME="fixture",
            GIT_COMMITTER_EMAIL="fixture@example.invalid",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            BIS_DIRECTORY="data",
            BIS_FAIL_ON="never",
            BIS_MAX="",
            BIS_QUESTION="question",
            BIS_CHOICES="choices",
            BIS_ANSWER="answer",
            BIS_TYPE="index",
            BIS_GROUP="",
        )
        if os.getenv("BIS_TEST_LINUX") == "1":
            engine = self.root / "docker"
            engine.write_text(
                "#!"
                + sys.executable
                + "\n"
                + (ACTION / "tests/linux_engine.py").read_text()
            )
            engine.chmod(0o700)
            self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        self.git("init", "-b", "main")
        self.put("data/old.jsonl", lines())
        self.put("untouched.jsonl", "bad\n")
        self.base = self.commit()
        self.git("checkout", "-b", "topic")

    def put(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf8")
        return path

    def git(self, *args):
        return subprocess.run(
            ["git", *args],
            env=self.env,
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def merge(self):
        self.head = self.commit()
        self.git("checkout", "main")
        self.git("merge", "--no-ff", "topic", "-m", "synthetic merge")
        self.env["GITHUB_SHA"] = self.git("rev-parse", "HEAD")
        self.event()

    def event(self, base=None, head=None):
        Path(self.env["GITHUB_EVENT_PATH"]).write_text(
            json.dumps(
                {
                    "number": 7,
                    "pull_request": {
                        "base": {"sha": base or self.base},
                        "head": {"sha": head or self.head},
                    },
                }
            )
        )

    def execute(self, status, **kw):
        env = self.env | kw
        for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
            Path(env[key]).write_text("")
        result = subprocess.run(
            [sys.executable, "-I", str(ACTION / "audit.py")],
            env=env,
            cwd=self.root,
            text=True,
            capture_output=True,
            check=False,
            timeout=240,
        )
        summary = Path(env["GITHUB_STEP_SUMMARY"]).read_text()
        output = Path(env["GITHUB_OUTPUT"]).read_text()
        self.assertNotIn(SECRET, result.stdout + result.stderr + summary + output)
        self.assertEqual(result.returncode, status, (result.stderr[-400:], summary))
        self.assertIn("Dataset audit", summary)
        meta = dict(item.split("=", 1) for item in output.splitlines())
        folder = meta.get("artifact_dir", "")
        reports = []
        if folder:
            self.assertEqual(Path(folder).parent, self.temp)
            for d in sorted(Path(folder).iterdir()):
                self.assertRegex(d.name, r"^file-[a-f0-9]{16}$")
                self.assertEqual(
                    {i.name for i in d.iterdir()}, {"report.html", "report.json"}
                )
                for p in d.iterdir():
                    self.assertNotIn(SECRET, p.read_text())
                reports.append(json.loads((d / "report.json").read_text()))
            self.assertTrue(reports)
        self.assertEqual(int(meta["reports"]), len(reports))
        return reports, summary

    def test_multiple_files_and_cli_parity(self):
        self.put(PATH, lines())
        pq.write_table(pa.Table.from_pylist(rows()), self.repo / "data/other.parquet")
        self.put("data/not-code.py", "raise SystemExit(8)")
        self.put("benchmark_integrity/__init__.py", "raise SystemExit(8)")
        self.put("scanner/action/audit.py", "raise SystemExit(8)")
        self.put("other/ignored.jsonl", "invalid")
        self.merge()
        self.put(PATH, "uncommitted invalid")
        reports, _ = self.execute(0)
        self.assertEqual(len(reports), 2)
        oracle = self.root / "oracle.jsonl"
        oracle.write_text(lines())
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark_integrity",
                "audit",
                "--input",
                str(oracle),
                "--out",
                str(self.root / "direct"),
            ],
            check=True,
            capture_output=True,
        )
        reference = json.loads((self.root / "direct/report.json").read_text())
        for report in reports:
            self.assertEqual(report["metrics"], reference["metrics"])
        self.assertEqual({r["source"]["format"] for r in reports}, {"jsonl", "parquet"})

    def test_empty_and_deletion(self):
        (self.repo / "data/old.jsonl").unlink()
        self.put("data/note.md", "ok")
        self.merge()
        self.assertEqual(self.execute(0)[0], [])
        self.assertEqual(self.execute(0, BIS_DIRECTORY="absent")[0], [])

    def test_rename_modified_and_no_path_interpolation(self):
        (self.repo / "data/old.jsonl").rename(self.repo / "data/new.jsonl")
        self.put("data/-$(touch LEAK).jsonl", lines())
        self.merge()
        reports, _ = self.execute(0)
        self.assertEqual(len(reports), 2)
        self.assertFalse((self.root / "LEAK").exists())

    def test_strict_threshold_and_default(self):
        self.put("data/old.jsonl", lines(60, 20))
        self.merge()
        for status, options in [
            (0, {}),
            (0, {"BIS_FAIL_ON": "excluded-rate", "BIS_MAX": "0.25"}),
            (1, {"BIS_FAIL_ON": "excluded-rate", "BIS_MAX": "0.249999999999999999"}),
        ]:
            with self.subTest(status=status):
                reports, _ = self.execute(status, **options)
                self.assertEqual(reports[0]["excluded_rows"], 20)

    def test_invalid_wins_over_threshold_and_valid_reports_survive(self):
        self.put(PATH, lines(60, 20))
        self.put("data/next.jsonl", SECRET)
        self.put("data/z.parquet", "broken")
        self.merge()
        reports, _ = self.execute(2, BIS_FAIL_ON="excluded-rate", BIS_MAX="0")
        self.assertEqual(len(reports), 1)

    def test_no_rows(self):
        self.put(PATH, "")
        self.merge()
        self.assertEqual(self.execute(2)[0], [])

    def test_lfs(self):
        self.put(
            "data/x.jsonl", "version https://git-lfs.github.com/spec/v1\n" + lines()
        )
        self.merge()
        self.assertEqual(self.execute(2)[0], [])

    def test_small_cardinality_and_marker_suppression(self):
        self.put(PATH, lines(4))
        self.put(
            "data/bucket.jsonl",
            lines()
            + json.dumps({"question": "q", "choices": ["q", "long"], "answer": 1}),
        )
        self.put(
            "data/marker.jsonl",
            lines()
            + json.dumps(
                {
                    "question": "q",
                    "choices": ["q ", "long", "two", "three"],
                    "answer": 1,
                }
            ),
        )
        self.merge()
        reports, summary = self.execute(0)
        self.assertFalse(reports)
        self.assertIn("Withheld: 3", summary)

    def test_suppressed_still_gates(self):
        self.put(PATH, lines(3, 1))
        self.merge()
        self.assertEqual(
            self.execute(1, BIS_FAIL_ON="excluded-rate", BIS_MAX="0.2")[0], []
        )

    def test_nested_label_schema(self):
        items = [
            {
                "item": {
                    "q": SECRET + str(i),
                    "c": {"text": ["one", "two"], "label": ["B", "A"]},
                },
                "gold": "A" if i % 2 else "B",
                "id": i,
            }
            for i in range(40)
        ]
        self.put(PATH, "".join(json.dumps(x) + "\n" for x in items))
        self.merge()
        reports, _ = self.execute(
            0,
            BIS_QUESTION="item.q",
            BIS_CHOICES="item.c",
            BIS_ANSWER="gold",
            BIS_TYPE="label",
            BIS_GROUP="id",
        )
        self.assertEqual(reports[0]["n"], 40)

    def test_bad_inputs(self):
        self.put("note", "x")
        self.merge()
        for values in (
            [
                {"BIS_DIRECTORY": d}
                for d in (
                    "../data",
                    "data/../x",
                    "/tmp",
                    "",
                    "data\nx",
                    ":(glob)*",
                    "data//x",
                )
            ]
            + [
                {"BIS_TYPE": "guess"},
                {"BIS_QUESTION": "--hf"},
                {"BIS_ANSWER": "a..b"},
                {"BIS_FAIL_ON": "true"},
                {"BIS_MAX": "0.5"},
            ]
            + [
                {"BIS_FAIL_ON": "excluded-rate", "BIS_MAX": v}
                for v in ("", "1.1", "-1", "NaN", "0.2e0", "Infinity")
            ]
        ):
            with self.subTest(values=values):
                self.assertEqual(self.execute(2, **values)[0], [])

    def test_wrong_event_or_parent(self):
        self.put("note", "x")
        self.merge()
        for kw in [
            {"GITHUB_EVENT_NAME": "pull_request_target"},
            {"GITHUB_REF": "refs/heads/main"},
            {"GITHUB_REF": "refs/pull/9/merge"},
            {"GITHUB_SHA": self.head},
            {"GITHUB_SHA": "HEAD"},
        ]:
            self.execute(2, **kw)
        for base, head in [
            (self.head, self.base),
            ("HEAD", self.head),
            (self.base, "0" * 40),
        ]:
            self.event(base, head)
            self.execute(2)
        self.event()
        self.git("checkout", "--detach", self.base)
        self.execute(2)

    def test_symlink(self):
        (self.repo / "data/link.jsonl").symlink_to("/etc/passwd")
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_control(self):
        self.put("data/a\n" + SECRET + ".jsonl", lines())
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_executable(self):
        self.put("data/exe.jsonl", lines()).chmod(0o755)
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_empty_lines_with_carriage_returns_count_towards_limit(self):
        self.put(PATH, "\r" * 50001 + lines())
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_small_exclusion_or_duplicate_group(self):
        self.put(PATH, lines(40, 1))
        self.put("data/two.jsonl", lines(40) + lines(1) * 11)
        self.merge()
        reports, summary = self.execute(0)
        self.assertFalse(reports, len(reports))
        self.assertIn("Withheld: 2", summary)

    def test_row_limit(self):
        self.put(PATH, "{}\n" * 50001 + lines())
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_byte_limit(self):
        self.put(PATH, lines() + " " * (16 * 1024 * 1024))
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_file_limit(self):
        for i in range(11):
            self.put(f"data/file{i}.jsonl", lines())
        self.merge()
        self.assertFalse(self.execute(2)[0])

    def test_real_shallow_checkout_and_step_order(self):
        self.put(PATH, lines(60, 20))
        self.merge()
        source = self.root / "original"
        self.repo.rename(source)
        subprocess.run(
            ["git", "clone", "--depth=2", source.as_uri(), str(self.repo)],
            check=True,
            capture_output=True,
        )
        self.assertEqual(self.git("rev-parse", "--is-shallow-repository"), "true")
        steps = yaml.safe_load((ACTION / "action.yml").read_text())["runs"]["steps"]
        by_id = {s["id"]: s for s in steps}
        self.assertEqual(list(by_id), ["checkout", "audit", "upload", "gate"])
        self.assertIn("steps.audit.outputs.reports", by_id["upload"]["if"])
        self.assertIn("!cancelled()", by_id["gate"]["if"])
        env = self.env | {"BIS_FAIL_ON": "excluded-rate", "BIS_MAX": "0.24"}
        run = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", by_id["audit"]["run"]],
            env=env,
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        output = dict(
            line.split("=", 1)
            for line in Path(env["GITHUB_OUTPUT"]).read_text().splitlines()
        )
        self.assertEqual(output["status"], "1")
        self.assertEqual(output["reports"], "1")
        self.assertEqual(len(list(Path(output["artifact_dir"]).glob("*/report.*"))), 2)
        for audit, uploaded, count, expected in [
            ("0", "skipped", "0", 0),
            ("1", "skipped", "0", 1),
            ("2", "skipped", "0", 2),
            ("0", "success", "0", 2),
            ("0", "success", "1", 0),
            ("1", "success", "1", 1),
            ("2", "success", "1", 2),
            ("1", "failure", "1", 2),
            ("0", "skipped", "1", 2),
            ("", "skipped", "1", 2),
        ]:
            gate = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", by_id["gate"]["run"]],
                env=env
                | {
                    "AUDIT_STATUS": audit,
                    "REPORT_COUNT": count,
                    "UPLOAD_OUTCOME": uploaded,
                },
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(gate.returncode, expected)
            self.assertEqual(
                Path(env["GITHUB_OUTPUT"]).read_text().splitlines()[-1],
                f"exit-code={expected}",
            )

    def test_reject_unexpected_report_fields(self):
        self.put(PATH, lines())
        self.merge()
        reports, _ = self.execute(0)
        altered = dict(reports[0], rows=rows(1))
        engine = self.root / "docker"
        engine.write_text(
            "#!"
            + sys.executable
            + "\nimport sys\nprint('sha256:'+'b'*64 if sys.argv[1]=='build' else "
            + repr(json.dumps(altered))
            + ")\n"
        )
        engine.chmod(0o700)
        self.assertEqual(
            self.execute(2, PATH=str(self.root) + os.pathsep + self.env["PATH"])[0], []
        )

    def test_non_dataset_path_is_a_noop(self):
        self.put("sibling/skip.jsonl", SECRET)
        self.merge()
        self.assertEqual(self.execute(0)[0], [])

    def test_gitlink_and_type_change(self):
        self.git(
            "update-index",
            "--add",
            "--cacheinfo",
            "160000," + self.base + ",data/submodule",
        )
        (self.repo / "data/submodule").mkdir()
        self.put("note", "x")
        self.merge()
        self.assertIn("160000", self.git("ls-tree", "HEAD", "data/submodule"))
        self.assertEqual(self.execute(2)[0], [])


class Manifest(unittest.TestCase):
    def test_pins_and_permissions(self):
        spec = yaml.load((ACTION / "action.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(spec["inputs"]["fail-on"]["default"], "never")
        self.assertEqual(spec["runs"]["using"], "composite")
        steps = spec["runs"]["steps"]
        for step in steps:
            if "uses" in step:
                self.assertRegex(
                    step["uses"], r"^actions/(checkout|upload-artifact)@[0-9a-f]{40}$"
                )
            if "run" in step:
                self.assertNotIn(chr(36) + "{{", step["run"])
        for key in ["persist-credentials", "lfs", "submodules"]:
            self.assertEqual(steps[0]["with"][key], "false")
        self.assertEqual(steps[0]["with"]["fetch-depth"], "2")
        example = yaml.load(
            (ACTION / "example.yml").read_text(), Loader=yaml.BaseLoader
        )
        self.assertEqual(list(example["on"]), ["pull_request"])
        self.assertEqual(example["permissions"], {"contents": "read"})
        self.assertNotIn("secrets.", (ACTION / "example.yml").read_text())
