"""Replay the frozen subset via physical temporary Parquet copies in parallel with simulation."""
import argparse
import json
import tempfile
from pathlib import Path

import experiment as study
import pyarrow as pa
import pyarrow.parquet as pq


def run(path, destination):
    study.require(study.digest(path) == study.CFG["data_sha256"], "Unexpected source")
    source = pq.read_table(path)
    docs = source.to_pylist()
    # Build the edited input directly from the source fields. No cached task or export.
    records = [dict(question=d["question"], choices=d["choices"]["text"],
                    answer=d["choices"]["label"].index(d["answerKey"])) for d in docs]
    study.init(records)
    checks = []
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        study.os.environ.update(HF_HOME=str(tmp / "hf"), HF_DATASETS_CACHE=str(tmp / "cache"))
        from lm_eval.api.task import ConfigurableTask
        from benchmark_integrity_lm_eval import audit_task

        for i, key in enumerate(study.schedule(replay=True)):
            rows, count = study.transformed(key)
            copies = [{**doc, "choices": {**doc["choices"], "text": row["choices"]}}
                      for doc, row in zip(docs, rows, strict=True)]
            for original, clone in zip(docs, copies, strict=True):
                restored = {**clone, "choices": {**clone["choices"], "text": original["choices"]["text"]}}
                study.require(restored == original, "A non-text field changed")
            data = tmp / f"split-{i}.parquet"
            pq.write_table(pa.Table.from_pylist(copies, schema=source.schema), data)
            task = ConfigurableTask(config={
                "task": "arc_easy", "output_type": "multiple_choice",
                "dataset_path": "parquet", "dataset_kwargs": {"data_files": {"test": str(data)}},
                "test_split": "test", "doc_to_text": "Question: {{question}}\nAnswer:",
                "doc_to_choice": "{{choices.text}}",
                "doc_to_target": "{{choices.label.index(answerKey)}}",
            })
            study.require(list(task.eval_docs) == copies, "Parquet round trip failed")
            output = tmp / f"reports-{i}"
            report = audit_task(task, out=output)
            metadata = json.loads((output / "adapter.json").read_text())
            study.require(report["excluded_rows"] == 0 and
                          report["input_rows"] == source.num_rows and
                          report == json.loads((output / "report.json").read_text()) and
                          metadata["profile"] == "arc_easy" and metadata["split"] == "test",
                          "Unexpected adapter output")
            checks.append({**study.fields(key, count, report), **metadata, "excluded": 0})
            print(f"Replayed {i+1}/{len(study.schedule(replay=True))}", flush=True)
    study.require(study.digest(path) == study.CFG["data_sha256"], "Source changed")
    with destination.open("x") as stream:
        json.dump(checks, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.parquet.resolve(), args.destination)
