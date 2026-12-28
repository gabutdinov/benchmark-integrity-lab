"""Audit trusted, already constructed lm-evaluation-harness tasks."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from lm_eval.api.task import ConfigurableTask

__all__ = ["audit_task"]
__version__ = "0.1.0"

_SPLITS = {"arc_easy": "test", "hellaswag": "validation"}


def _profile(task: ConfigurableTask) -> tuple[str, str]:
    if not isinstance(task, ConfigurableTask):
        raise TypeError("Expected a loaded lm_eval ConfigurableTask.")
    config = task.config
    name = config.task
    if type(name) is not str or name not in _SPLITS:
        raise ValueError("Supported tasks are arc_easy and hellaswag.")
    if (
        task.OUTPUT_TYPE != "multiple_choice"
        or config.output_type != "multiple_choice"
        or task.multiple_input
        or task.multiple_target
        or getattr(task, "MULTIMODAL", False)
        or getattr(task, "UNSAFE_CODE", False)
    ):
        raise ValueError(
            "Expected a text-only single-input, single-gold multiple_choice task."
        )
    split = config.test_split if task.has_test_docs() else config.validation_split
    if split != _SPLITS[name] or task.has_test_docs() != (name == "arc_easy"):
        raise ValueError("Expected ARC-Easy test or HellaSwag validation.")
    return name, split


class _InvalidRow(ValueError):
    """Only fixed messages are safe to show to callers."""


def _record(task: ConfigurableTask, profile: str, doc: dict) -> dict:
    question = task.doc_to_text(doc)
    choices = task.doc_to_choice(doc)
    gold = task.doc_to_target(doc)
    if type(question) is not str:
        raise _InvalidRow("Expected a text prompt.")
    if (
        type(choices) is not list
        or not 2 <= len(choices) <= 100
        or not all(type(s) is str for s in choices)
    ):
        raise _InvalidRow("Expected a list of 2 to 100 text options.")
    if type(gold) is not int or not 0 <= gold < len(choices):
        raise _InvalidRow("Expected a single zero-based integer target in range.")
    # Let the scanner count repeated options, including repeated letters.
    if len(set(choices)) == len(choices) and all(
        len(s.strip()) == 1 and s.strip().isascii() and s.strip().isalpha()
        for s in choices
    ):
        raise _InvalidRow("Letter-only choices are ambiguous.")

    # Validate against the profile's source fields. Never infer indices from letters.
    if profile == "arc_easy":
        source = doc["choices"]
        labels = source["label"]
        if (
            choices != source["text"]
            or type(labels) is not list
            or len(labels) != len(choices)
            or not all(type(x) is str and x and x == x.strip() for x in labels)
            or len(set(labels)) != len(labels)
            or set(choices) == set(labels)
            or labels[gold] != doc["answerKey"]
        ):
            raise _InvalidRow("ARC choices, labels or key are inconsistent.")
    else:
        # The harness's process_docs produces choices and a numeric gold field.
        if (
            choices != doc["choices"]
            or type(doc["gold"]) is not int
            or doc["gold"] != gold
            or type(doc["label"]) not in (int, str)
            or str(gold) != str(doc["label"])
        ):
            raise _InvalidRow("Inconsistent HellaSwag choices or key.")
    return {"question": question, "choices": choices, "answer": gold}


def _export(task: ConfigurableTask, profile: str, path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        try:
            for doc in task.eval_docs:
                record = _record(task, profile, doc)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except _InvalidRow:
            raise
        except Exception:  # noqa: BLE001 - callback errors may contain raw records
            raise ValueError(
                "Could not export the evaluation split. Check options, labels, single integer "
                "targets and temporary storage."
            ) from None


def _scan(source: Path, stage: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "benchmark_integrity",
                "audit",
                "--input",
                str(source),
                "--out",
                str(stage),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        raise RuntimeError("Could not start the installed scanner.") from None
    if result.returncode == 2:
        raise ValueError(
            "Scanner rejected the input or output. Check scorable rows and write access."
        )
    if result.returncode:
        raise RuntimeError(
            "Scanner failed. Install both packages in the same environment."
        )
    for name in ("report.json", "report.html"):
        file = stage / name
        if not file.is_file() or not file.stat().st_size:
            raise RuntimeError("Scanner output incomplete.")
    return json.loads((stage / "report.json").read_text(encoding="utf-8"))


def audit_task(task: ConfigurableTask, *, out: str | Path) -> dict[str, Any]:
    """Write two scanner reports and adapter.json to a new directory.

    Accept only trusted tasks. Task methods run Python in this process.
    Returns the same aggregate data as report.json.
    """
    profile, split = _profile(task)
    dest = Path(out).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new report directory.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Stage reports next to the destination. Never move any row data into it.
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "reports"
        with TemporaryDirectory() as scratch:
            source = Path(scratch) / "rows.jsonl"
            _export(task, profile, source)
            report = _scan(source, stage)
        metadata = {
            "adapter": __version__,
            "profile": profile,
            "split": split,
            "lm_eval": version("lm-eval"),
            "scanner": report["version"],
            "transformed_sha256": report["source"]["sha256"],
        }
        (stage / "adapter.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Choose a new report directory.")
        stage.rename(dest)
    return report
