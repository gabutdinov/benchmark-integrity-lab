"""Offline integration checks with local datasets and real harness transforms."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks.hellaswag.utils import process_docs


def make_task(path, rows, profile="arc_easy", **overrides):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    if profile == "arc_easy":
        fields = {
            "test_split": "test",
            "doc_to_text": "Question: {{question}}\nAnswer:",
            "doc_to_choice": "{{choices.text}}",
            "doc_to_target": "{{choices.label.index(answerKey)}}",
        }
        split = "test"
    else:
        fields = {
            "validation_split": "validation",
            "doc_to_text": "{{query}}",
            "doc_to_choice": "choices",
            "doc_to_target": "{{label}}",
            "process_docs": process_docs,
        }
        split = "validation"
    config = dict(
        task=profile,
        dataset_path="json",
        dataset_kwargs={"data_files": {split: str(path)}},
        output_type="multiple_choice",
        **fields,
    )
    config.update(overrides)
    return ConfigurableTask(config=config)


def arc(q="PRIVATE_Q", opts=("PRIVATE_LONG", "bb", "ccc"), key="B"):
    return {
        "question": q,
        "choices": {"label": ["D", "B", "A"], "text": list(opts)},
        "answerKey": key,
        "id": "PRIVATE_ID",
    }


def hella(i, endings, label="1"):
    return {
        "activity_label": "PRIVATE_ACTIVITY",
        "ctx_a": f"Part {i}",
        "ctx_b": "rest",
        "endings": endings,
        "label": label,
        "source_id": "PRIVATE_ID",
    }


class AdapterTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.out = self.root / "results"
        self.src = self.root / "PRIVATE_FILENAME.jsonl"
        self.tmp = self.root / "work"
        self.tmp.mkdir()
        # Keep fixture setup outside the adapter's scratch space.
        self.task = make_task(self.src, [arc(), arc("q2", ("a", "second", "zzz"), "D")])

    def audit(self, task):
        from benchmark_integrity_lm_eval import audit_task

        with patch("tempfile.tempdir", str(self.tmp)):
            result = audit_task(task, out=self.out)
        self.assertEqual(list(self.tmp.iterdir()), [])
        return result

    def parity(self, task, expected, profile, split):
        raw = self.root / "oracle.jsonl"
        raw.write_text(
            "".join(
                json.dumps(
                    {"question": q, "choices": c, "answer": a}, ensure_ascii=False
                )
                + "\n"
                for q, c, a in expected
            ),
            encoding="utf-8",
        )
        cli = self.root / "direct"
        subprocess.run(
            [
                str(
                    Path(sys.executable).with_name(
                        "benchmark-integrity"
                        + (".exe" if sys.platform == "win32" else "")
                    )
                ),
                "audit",
                "--input",
                str(raw),
                "--out",
                str(cli),
            ],
            check=True,
            capture_output=True,
        )
        result = self.audit(task)
        self.assertEqual(
            result, json.loads((cli / "report.json").read_text(encoding="utf-8"))
        )
        for name in ("report.json", "report.html"):
            self.assertEqual((cli / name).read_bytes(), (self.out / name).read_bytes())
        self.assertEqual(
            {f.name for f in self.out.iterdir()},
            {"report.json", "report.html", "adapter.json"},
        )
        meta = json.loads((self.out / "adapter.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["profile"], meta["split"]), (profile, split))
        self.assertEqual(meta["lm_eval"], "0.4.13")
        self.assertEqual(meta["scanner"], "0.1.1")
        self.assertEqual(meta["transformed_sha256"], result["source"]["sha256"])
        for f in self.out.iterdir():
            body = f.read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_", body)
            self.assertNotIn(str(self.root), body)
        return result

    def test_arc_non_alphabetical_labels(self):
        data = self.parity(
            self.task,
            [
                ("Question: PRIVATE_Q\nAnswer:", ["PRIVATE_LONG", "bb", "ccc"], 1),
                ("Question: q2\nAnswer:", ["a", "second", "zzz"], 0),
            ],
            "arc_easy",
            "test",
        )
        self.assertEqual(data["position_distribution"]["3"]["gold_counts"], [1, 1, 0])

    def test_hellaswag_after_processing(self):
        t = make_task(
            self.src,
            [
                hella(1, ["  PRIVATE_X   ", "y [tail]", "a", "b"]),
                hella(2, ["z[one]", "z[two]", "c", "d"]),
                hella(3, ["é", "zz", "y", "a"], "0"),
            ],
            "hellaswag",
        )
        data = self.parity(
            t,
            [
                ("PRIVATE_ACTIVITY: Part 1 Rest", ["PRIVATE_X", "y ", "a", "b"], 1),
                ("PRIVATE_ACTIVITY: Part 2 Rest", ["z", "z", "c", "d"], 1),
                ("PRIVATE_ACTIVITY: Part 3 Rest", ["é", "zz", "y", "a"], 0),
            ],
            "hellaswag",
            "validation",
        )
        self.assertEqual(data["exclusions"], {"duplicate_choice_text": 1})
        self.assertEqual(data["metrics"]["unique_trailing_whitespace"]["covered_n"], 1)

    def test_normalized_duplicate_and_conflicting_gold(self):
        t = make_task(
            self.src, [arc(), arc(key="A"), arc("bad", ("é", "e\u0301", "abc"))]
        )
        r = self.audit(t)
        self.assertEqual(r["exclusions"], {"duplicate_choice_text": 1})
        self.assertEqual(r["duplicates"]["conflicting_gold_groups"], 1)
        self.assertEqual(r["unique_choice_set_n"], 0)

    def reject(self, t):
        with self.assertRaises(ValueError) as exc:
            self.audit(t)
        self.assertNotIn("PRIVATE_", str(exc.exception))
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_reject_object_and_other_profiles(self):
        with self.assertRaises(TypeError):
            self.audit(object())
        self.task.config.task = "mmlu"
        self.reject(self.task)

    def test_reject_modes(self):
        for name, value in [
            ("multiple_input", 3),
            ("multiple_target", 1),
            ("MULTIMODAL", True),
            ("OUTPUT_TYPE", "generate_until"),
            ("UNSAFE_CODE", True),
        ]:
            with (
                self.subTest(name=name),
                patch.object(self.task, name, value, create=True),
            ):
                self.reject(self.task)

    def test_reject_wrong_split(self):
        self.task.config.test_split = "PRIVATE_SPLIT"
        self.reject(self.task)

    def test_list_target(self):
        self.reject(make_task(self.src, [arc()], doc_to_target=[1]))

    def test_reject_bad_types_after_first_row(self):
        for value in ("B", "1", True, 1.0, [1], None, -1, 3):
            with (
                self.subTest(value=value),
                patch.object(self.task, "doc_to_target", side_effect=[1, value]),
            ):
                self.reject(self.task)
        for method, value in [
            ("doc_to_text", 3),
            ("doc_to_choice", ("one", "two")),
            ("doc_to_choice", ["a", 2, "b"]),
        ]:
            with (
                self.subTest(method=method),
                patch.object(self.task, method, return_value=value),
            ):
                self.reject(self.task)

    def test_label_only(self):
        self.reject(make_task(self.src, [arc()], doc_to_choice=["A", "B", "C"]))
        self.reject(make_task(self.src, [arc(opts=("A", "B", "C"))]))

    def test_ambiguous_labels_or_misleading_index(self):
        row = arc()
        row["choices"]["label"] = ["B", "B", "D"]
        self.reject(make_task(self.src, [row]))
        with patch.object(self.task, "doc_to_target", return_value=0):
            self.reject(self.task)

    def test_cli_error_all_invalid(self):
        self.reject(make_task(self.src, [arc(opts=("a", "a", "b"))]))

    def test_callback_error_private_cleanup(self):
        captured = io.StringIO()
        with (
            contextlib.redirect_stdout(captured),
            contextlib.redirect_stderr(captured),
            patch.object(
                self.task,
                "doc_to_text",
                side_effect=["ok", RuntimeError("PRIVATE_ROW")],
            ),
        ):
            self.reject(self.task)
        self.assertNotIn("PRIVATE_", captured.getvalue())

    def test_cli_start_failure_cleans_scratch(self):
        with (
            patch("subprocess.run", side_effect=OSError("PRIVATE_COMMAND")),
            self.assertRaisesRegex(RuntimeError, "Could not start") as ctx,
        ):
            self.audit(self.task)
        self.assertNotIn("PRIVATE_", str(ctx.exception))
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertFalse(self.out.exists())

    def test_existing_output_untouched(self):
        self.out.mkdir()
        keep = self.out / "report.json"
        keep.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.audit(self.task)
        self.assertEqual(keep.read_text(), "keep")
        self.assertEqual(list(self.out.iterdir()), [keep])

    def test_ambiguous_whitespace_labels(self):
        row = arc()
        row["choices"]["label"] = [" B ", "B", "D"]
        self.reject(make_task(self.src, [row]))

    def test_wrong_split_role_even_with_same_name(self):
        self.task.config.test_split = None
        self.task.config.validation_split = "test"
        self.reject(self.task)

    def test_incomplete_cli_output_is_not_published(self):
        def partial(args, **kwargs):
            stage = Path(args[args.index("--out") + 1])
            stage.mkdir()
            (stage / "report.json").write_text(
                json.dumps({"version": "0.1.1", "source": {"sha256": "0" * 64}})
            )
            return subprocess.CompletedProcess(args, 0)

        with (
            patch("subprocess.run", side_effect=partial),
            self.assertRaises(RuntimeError),
        ):
            self.audit(self.task)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_private_scratch_and_staging_cleanup_on_commit_failure(self):
        actual_run = subprocess.run
        paths = []

        def observe(args, **kwargs):
            path = Path(args[args.index("--input") + 1])
            paths.append(path)
            if sys.platform != "win32":
                self.assertEqual(path.parent.stat().st_mode & 0o077, 0)
            self.assertTrue(path.is_file())
            return actual_run(args, **kwargs)

        with (
            patch("subprocess.run", side_effect=observe),
            patch.object(Path, "rename", side_effect=OSError("write error")),
            self.assertRaises(OSError),
        ):
            self.audit(self.task)
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse(self.out.exists())
        self.assertEqual(
            {p.name for p in self.root.iterdir()}, {self.src.name, self.tmp.name}
        )

    def test_report_versions_and_each_transform_once(self):
        with (
            patch.object(self.task, "doc_to_text", wraps=self.task.doc_to_text) as text,
            patch.object(
                self.task, "doc_to_choice", wraps=self.task.doc_to_choice
            ) as choices,
            patch.object(
                self.task, "doc_to_target", wraps=self.task.doc_to_target
            ) as target,
        ):
            self.audit(self.task)
        self.assertEqual(
            [text.call_count, choices.call_count, target.call_count], [2, 2, 2]
        )
        meta = json.loads((self.out / "adapter.json").read_text())
        self.assertEqual(meta["adapter"], "0.1.0")
