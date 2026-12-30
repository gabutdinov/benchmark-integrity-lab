"""Offline controlled length edits on a pinned local ARC-Easy test split."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
             "HF_DATASETS_DISABLE_PROGRESS_BARS"):
    os.environ[name] = "1"

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from benchmark_integrity import core

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
SCHEMA = core.Schema()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flag(lower):
    return int(lower > 0)


def wilson(hits, n):
    require(0 <= hits <= n and n > 0, "Invalid binomial counts")
    z = 1.959963984540054
    p = hits / n
    center = (hits + z*z / 2) / (n + z*z)
    radius = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return (0. if hits == 0 else center - radius,
            1. if hits == n else center + radius)


def schedule(replay=False):
    reps = CFG["replay_reps"] if replay else range(CFG["reps"])
    nulls = [*reps, CFG["extra_null_replay"]] if replay else range(CFG["null_reps"])
    return ([("baseline", 0, 0)] +
            [(a, b, i) for b in CFG["arm_bp"] for i in reps for a in ("target", "sham")] +
            [("null", 10000, i) for i in nulls])


def design(bp, rep, counts):
    seed = np.random.SeedSequence([CFG["injection_seed"], bp, rep])
    g = np.random.Generator(np.random.PCG64(seed))
    return (g.random(len(counts)) < bp / 10000,
            (g.random(len(counts)) * counts).astype(int))


def edit(source, center):
    raw = source["choices"]
    k = len(raw)
    require(k in (3, 4, 5) and 0 <= center < k, "Invalid centre or arity")
    lengths = [len(core.normalize(x)) for x in raw]
    u = (max(lengths) + 4) // 3
    targets = [7*u] * k
    targets[center] = 5*u
    targets[(center + 1) % k] = 3*u
    padded = [x + " " + "·" * (limit - n - 1)
              for x, limit, n in zip(raw, targets, lengths, strict=True)]
    result = {**source, "choices": padded}
    row = core.parse_record(result, SCHEMA)
    observed = [len(x) for x in row.options]
    require(observed == targets and len(set(row.options)) == k and
            all(x.startswith(y + " ") for x, y in zip(padded, raw, strict=True)),
            "Broken padding invariant")
    wins = [sum(a <= 2*b <= 3*a for b in observed) for a in observed]
    require(wins.count(k) == 1 and wins[center] == k and
            core.score_row(row)["length_window"][0] == float(source["answer"] == center),
            "Unexpected length-window outcome")
    return result


def build(records, arm, mask, centers):
    require(arm in ("baseline", "target", "sham", "null"), "Invalid arm")
    return [edit(obj, obj["answer"] if arm == "target" else int(center)) if active else obj
            for obj, active, center in zip(records, mask, centers, strict=True)]


def prepare(path, tmp):
    require(digest(path) == CFG["data_sha256"], "Unexpected Parquet SHA-256")
    for dep, wanted in CFG["versions"].items():
        require(version(dep) == wanted, "Version mismatch for " + dep)
    os.environ.update(HF_HOME=str(tmp / "hf"), HF_DATASETS_CACHE=str(tmp / "cache"))
    import benchmark_integrity_lm_eval as adapter
    from lm_eval.api.task import ConfigurableTask
    require(digest(core.__file__) == CFG["core_sha256"] and
            digest(adapter.__file__) == CFG["adapter_sha256"], "Source mismatch")
    task = ConfigurableTask(config={
        "task": "arc_easy", "output_type": "multiple_choice",
        "dataset_path": "parquet", "dataset_kwargs": {"data_files": {"test": str(path)}},
        "test_split": "test", "doc_to_text": "Question: {{question}}\nAnswer:",
        "doc_to_choice": "{{choices.text}}",
        "doc_to_target": "{{choices.label.index(answerKey)}}",
    })
    require(adapter._profile(task) == ("arc_easy", "test"), "Profile mismatch")
    source = tmp / "validated.jsonl"
    adapter._export(task, "arc_easy", source)
    records = [json.loads(line) for line in source.read_text().rstrip("\n").split("\n")]
    docs = list(task.eval_docs)
    require(len(records) == len(docs) == CFG["n"], "Split size mismatch")
    for doc, record in zip(docs, records, strict=True):
        expected = {"question": "Question: " + doc["question"] + "\nAnswer:",
                    "choices": doc["choices"]["text"],
                    "answer": doc["choices"]["label"].index(doc["answerKey"])}
        require(record == expected, "Task transformation differs from pinned profile")
        core.parse_record(record, SCHEMA)
    return adapter, task, records, docs


def init(records):
    global SOURCE, COUNTS, ROWS
    SOURCE = records
    COUNTS = np.array([len(x["choices"]) for x in records])
    ROWS = [core.parse_record(x, SCHEMA) for x in records]


def transformed(key):
    arm, bp, rep = key
    mask, centers = design(bp, rep, COUNTS)
    return build(SOURCE, arm, mask, centers), int(mask.sum())


def fields(key, edited, report):
    require(report["n"] == CFG["n"] and report["resamples"] == CFG["resamples"]
            and report["seed"] == CFG["seed"], "Audit defaults changed")
    metric = report["metrics"][CFG["endpoint"]]
    lo, hi = metric["lift_ci95"]
    return dict(arm=key[0], bp=key[1], rep=key[2], edited=edited, n=report["n"],
                clusters=report["clusters"], chance=report["metrics"]["chance"]["accuracy"],
                accuracy=metric["accuracy"], lift=metric["lift"], lo=lo, hi=hi,
                detected=flag(lo))


def one(key):
    records, edited = transformed(key)
    rows = [base if x is src else core.parse_record(x, SCHEMA)
            for x, src, base in zip(records, SOURCE, ROWS, strict=True)]
    return fields(key, edited, core.audit(rows))


def simulate(records, path, workers):
    keys = schedule()
    ctx = multiprocessing.get_context("spawn")
    with path.open("x", newline="") as f, ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(records,), mp_context=ctx
    ) as pool:
        for i, result in enumerate(pool.map(one, keys), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=result.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            if i == 1 or i % 50 == 0 or i == len(keys):
                f.flush()
                print(f"Scanned {i}/{len(keys)}", flush=True)


def inventory(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["arm"], int(r["bp"]), int(r["rep"])) for r in rows]
    require(keys == schedule(), "Unexpected trial order, duplicates or incomplete run")
    return dict(zip(keys, rows, strict=True))


def replay(adapter, task, records, docs, path, tmp):
    from datasets import Dataset
    init(records)
    observed = inventory(path)
    checked = []
    for i, key in enumerate(schedule(replay=True)):
        rows, count = transformed(key)
        copies = [{**d, "choices": {**d["choices"], "text": obj["choices"]}}
                  for d, obj in zip(docs, rows, strict=True)]
        for orig, clone in zip(docs, copies, strict=True):
            require(orig["choices"]["label"] == clone["choices"]["label"] and
                    orig["answerKey"] == clone["answerKey"] and
                    orig["question"] == clone["question"], "Unexpected copy")
        task.dataset["test"] = Dataset.from_list(copies)
        out = tmp / f"replay-{i}"
        report = adapter.audit_task(task, out=out)
        got = fields(key, count, report)
        require(not report["excluded_rows"] and report["input_rows"] == len(records)
                and {k: str(v) for k, v in got.items()} == observed[key], "Replay mismatch")
        meta = json.loads((out / "adapter.json").read_text())
        require(meta["profile"] == "arc_easy" and meta["split"] == "test",
                "Unexpected replay profile")
        checked.append({**got, **meta, "excluded": report["excluded_rows"]})
        print(f"Replayed {i+1}/{len(schedule(replay=True))}", flush=True)
    with path.with_name("parity.json").open("x") as f:
        json.dump(checked, f, indent=2, sort_keys=True)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--mode", choices=("all", "simulate", "replay"), default="all")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "trials.csv"
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        adapter, task, records, docs = prepare(args.parquet.resolve(), tmp)
        if args.mode != "replay":
            simulate(records, path, args.workers)
        if args.mode != "simulate":
            replay(adapter, task, records, docs, path, tmp)
    require(digest(args.parquet) == CFG["data_sha256"], "Source changed")


if __name__ == "__main__":
    main()
