"""Run a synthetic demo or check a hash-pinned local Parquet file offline."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

DIGESTS = {
    "arc_easy": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "hellaswag": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(DIGESTS), default="arc_easy")
    parser.add_argument(
        "--parquet", type=Path, help="Local pinned split (omit for the ARC demo)"
    )
    args = parser.parse_args()
    if args.parquet:
        with args.parquet.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[args.profile]:
                parser.error("Unexpected file digest for this profile")
    elif args.profile != "arc_easy":
        parser.error("Provide the pinned HellaSwag validation file via --parquet")

    with tempfile.TemporaryDirectory() as tmp:
        # Set these before importing datasets or lm_eval in this standalone process.
        os.environ.update(
            HF_HOME=tmp,
            HF_DATASETS_CACHE=str(Path(tmp) / "datasets"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_DATASETS_DISABLE_PROGRESS_BARS="1",
        )
        from lm_eval.api.task import ConfigurableTask
        from lm_eval.tasks.hellaswag.utils import process_docs

        from benchmark_integrity_lm_eval import audit_task

        data = args.parquet
        if data is None:
            data = Path(tmp) / "demo.jsonl"
            with data.open("w", encoding="utf-8") as f:
                for i in range(12):
                    row = {
                        "question": f"Synthetic {i}",
                        "choices": {
                            "label": ["D", "B", "A", "C"],
                            "text": ["a", "bb", "ccc", "dddd"],
                        },
                        "answerKey": "B" if i < 9 else "A",
                    }
                    print(json.dumps(row), file=f)
        if args.profile == "arc_easy":
            split = "test"
            fields = {
                "test_split": split,
                "doc_to_text": "Question: {{question}}\nAnswer:",
                "doc_to_choice": "{{choices.text}}",
                "doc_to_target": "{{choices.label.index(answerKey)}}",
            }
        else:
            split = "validation"
            fields = {
                "validation_split": split,
                "process_docs": process_docs,
                "doc_to_text": "{{query}}",
                "doc_to_choice": "choices",
                "doc_to_target": "{{label}}",
            }
        task = ConfigurableTask(
            config={
                "task": args.profile,
                "output_type": "multiple_choice",
                "dataset_path": "parquet" if args.parquet else "json",
                "dataset_kwargs": {"data_files": {split: str(data.resolve())}},
                **fields,
            }
        )
        report = audit_task(task, out=args.out)
        print(
            f"Scored {report['n']}/{report['input_rows']}, excluded {report['excluded_rows']}"
        )


if __name__ == "__main__":
    main()
