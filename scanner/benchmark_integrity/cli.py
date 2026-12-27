"""Command line entry point for the local scanner."""

from __future__ import annotations

import argparse
import json
import platform
import re
import tempfile
from collections import Counter
from dataclasses import asdict
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError, URLError

from . import __version__
from .core import InvalidRecord, Schema, audit, parse_record
from .report import html_report
from .source import PRESETS, digest, download, hf_url, read_records, require_parquet


def parser():
    p = argparse.ArgumentParser(
        prog="benchmark-integrity",
        description="Benchmark Integrity Scanner: reproducible MCQA dataset diagnostics",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser(
        "audit",
        allow_abbrev=False,
        help="Audit a local JSONL/Parquet or public pinned Hub file",
    )
    s = a.add_mutually_exclusive_group(required=True)
    s.add_argument("--input", type=Path, help="Local JSONL or Parquet")
    s.add_argument("--hf", help="Public dataset owner/name")
    s.add_argument(
        "--preset", choices=sorted(PRESETS), help="Known pinned sources and schemas"
    )
    a.add_argument("--revision", help="Full Hub commit SHA")
    a.add_argument("--file", help="Path within the dataset repository")
    a.add_argument("--sha256", help="Optional anticipated input SHA-256")
    a.add_argument("--question-field", help="Question path (default question)")
    a.add_argument(
        "--choices-field", help="Choice list or labeled object (default choices)"
    )
    a.add_argument("--answer-field", help="Gold key path (default answer)")
    a.add_argument("--answer-type", choices=["index", "label", "text"])
    a.add_argument("--group-field", help="Exact cluster ID path, e.g. metadata.source")
    a.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory (report.json, report.html)",
    )
    a.add_argument("--title", help="Visible in both reports. Use a non-sensitive name.")
    a.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Paired cluster bootstrap draws (0 disables, max 10000)",
    )
    a.add_argument("--seed", type=int, default=17)
    return p


def run(args):
    if not 0 <= args.bootstrap <= 10000 or args.seed < 0:
        raise ValueError("bootstrap must be 0..10000 and seed nonnegative")
    if args.out.exists() and (
        not args.out.is_dir()
        or any(
            (args.out / f).exists() or (args.out / f).is_symlink()
            for f in ["report.json", "report.html"]
        )
    ):
        raise ValueError("Output report already exists; choose a new directory")
    preset = PRESETS.get(args.preset, {})
    if args.input and any([args.revision, args.file]):
        raise ValueError("--revision/--file require --hf")
    if args.preset and any([args.revision, args.file]):
        raise ValueError("Preset already pins revision and file")
    if args.sha256 is not None and not re.fullmatch("[0-9a-fA-F]{64}", args.sha256):
        raise ValueError("--sha256 requires a 64-character hexadecimal SHA-256")
    if args.sha256 and preset and args.sha256.lower() != preset["sha256"]:
        raise ValueError(
            "SHA-256 conflicts with the pinned preset. Check the file and revision."
        )
    expected = preset.get("sha256") or args.sha256
    if any(
        x is not None and any(not k.strip() for k in x.split("."))
        for x in (
            args.question_field,
            args.choices_field,
            args.answer_field,
            args.group_field,
        )
    ):
        raise ValueError("Field paths must contain nonempty names separated by dots")
    schema = Schema(
        args.question_field or preset.get("question_field", "question"),
        args.choices_field or preset.get("choices_field", "choices"),
        args.answer_field or preset.get("answer_field", "answer"),
        args.answer_type or preset.get("answer_type", "index"),
        args.group_field or preset.get("group_field"),
    )
    with tempfile.TemporaryDirectory(prefix="benchmark-integrity-") as tmp:
        if args.input:
            path = args.input
            src = {"type": "local", "format": path.suffix.lstrip(".")}
        else:
            repo = preset["repo"] if preset else args.hf
            rev = args.revision or preset.get("revision")
            file = args.file or preset.get("file")
            url = hf_url(repo, rev, file)
            path = Path(tmp) / Path(file).name
            if path.suffix == ".parquet":
                require_parquet()
            download(url, path)
            src = {
                "type": "hugging_face",
                "dataset": repo,
                "revision": rev,
                "file": file,
                "url": url,
            }
        sha = digest(path)
        if expected and sha.lower() != expected.lower():
            raise ValueError(
                f"Input SHA-256 mismatch. Expected {expected}, received {sha}. Verify the source before retrying."
            )
        src["sha256"] = sha
        src["schema"] = asdict(schema)
        exclusions = Counter()
        rows = []
        input_rows = 0
        for raw, err in read_records(path):
            input_rows += 1
            if err:
                exclusions[err] += 1
                continue
            try:
                rows.append(parse_record(raw, schema))
            except InvalidRecord as exc:
                exclusions[str(exc)] += 1
        if not rows:
            reasons = (
                ", ".join(f"{k}={n}" for k, n in sorted(exclusions.items()))
                or "empty input"
            )
            raise ValueError(
                f"No scorable rows ({reasons}). Check --question-field, --choices-field, --answer-field, --answer-type and --group-field."
            )
        result = audit(rows, args.bootstrap, args.seed)
        runtime = {"python": platform.python_version(), "numpy": version("numpy")}
        if path.suffix == ".parquet":
            runtime["pyarrow"] = version("pyarrow")
    result.update(
        {
            "version": __version__,
            "runtime": runtime,
            "title": args.title or args.preset or src.get("dataset") or "Local dataset",
            "source": src,
            "input_rows": input_rows,
            "excluded_rows": sum(exclusions.values()),
            "exclusions": dict(exclusions),
            "group_policy": "Explicit group field: " + schema.group_field
            if schema.group_field
            else "Normalized question stem",
            "warnings": [],
            "limitations": [
                "Exploratory fixed rules, no model inference",
                "Expected fractional tie credit",
                "Intervals are descriptive, no multiplicity correction",
                "Exact normalized stem + choice-set duplicate check; no semantic deduplication",
            ],
        }
    )
    if result["resamples"] and (result["resamples"] < 1000 or result["clusters"] < 20):
        result["warnings"].append(
            "Intervals may be unstable with few draws or groups. Check group support and use at least 1,000 draws for exploration."
        )
    json_text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    html = html_report(result)
    args.out.mkdir(parents=True, exist_ok=True)
    # Exclusive writes avoid unintentionally replacing a previous report.
    with (args.out / "report.json").open("x", encoding="utf-8") as f:
        f.write(json_text)
    with (args.out / "report.html").open("x", encoding="utf-8") as f:
        f.write(html)
    print(
        f"Scored {result['n']:,}/{input_rows:,} rows; excluded {result['excluded_rows']:,}."
    )
    print(f"Reports: {args.out / 'report.json'} and {args.out / 'report.html'}")
    return 0


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        return run(a)
    except HTTPError as exc:
        p.exit(
            2,
            f"Error: Hub HTTP {exc.code}. Verify public access, revision and file path.\n",
        )
    except (URLError, HTTPException, TimeoutError) as exc:
        p.exit(
            2,
            f"Error: Hub download failed ({type(exc).__name__}). Check connectivity or use --input.\n",
        )
    except (ValueError, OSError) as exc:
        # Structured schema errors contain no row values.
        p.exit(2, f"Error: {exc}\n")
