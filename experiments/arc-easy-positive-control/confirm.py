"""Cross-check the aggregate table and optionally the documented original adapter run."""
import csv
import json
from math import fsum, isclose
from pathlib import Path
import sys

from scipy.stats import binomtest


def read(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def equal(a, b):
    if not isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"Values disagree: {a} vs {b}")


def confirm(directory, original=None):
    records = read(directory / "trials.csv")
    table = read(directory / "summary.csv")
    base = records[0]
    equal(base["chance"], (7/3 + 2365/4 + 4/5) / 2376)
    equal(base["detected"], 0)
    if original is not None:
        report = json.loads((original / "report.json").read_text())
        adapter = json.loads((original / "adapter.json").read_text())
        replay = json.loads((directory / "parity.json").read_text())[0]
        metric = report["metrics"]["length_window"]
        for k in ("n", "clusters"):
            equal(report[k], base[k])
        equal(report["excluded_rows"], 0)
        equal(report["metrics"]["chance"]["accuracy"], base["chance"])
        for k in ("accuracy", "lift"):
            equal(metric[k], base[k])
        for a, k in zip(metric["lift_ci95"], ("lo", "hi"), strict=True):
            equal(a, base[k])
        if any(replay[k] != value for k, value in adapter.items()):
            raise ValueError("Adapter metadata mismatch")
        print("Original public example and baseline agree.")
    if len(table) != 7 or len(records) != 1601:
        raise ValueError("Wrong output inventory")
    for r in table:
        matches = [x for x in records if x["bp"] == r["bp"] and x["arm"] == r["arm"]]
        n = len(matches)
        hits = sum(float(x["lo"]) > 0 for x in matches)
        equal(n, r["trials"])
        equal(hits, r["flags"])
        equal(hits/n, r["rate"])
        wilson = binomtest(hits, n).proportion_ci(method="wilson")
        equal(wilson.low, r["wilson_low"])
        equal(wilson.high, r["wilson_high"])
        edited = [int(x["edited"]) for x in matches]
        equal(sum(edited)/(2376*n), r["mean_fraction"])
        equal(sum(edited)/n, r["mean_edited"])
        equal(min(edited), r["min_edited"])
        equal(max(edited), r["max_edited"])
        score = fsum(float(x["accuracy"]) for x in matches)/n
        equal(score, r["mean_accuracy"])
        equal(score-float(base["chance"]), r["mean_lift"])
        equal(score-float(base["accuracy"]), r["mean_change_from_original"])
        if r["arm"] == "target":
            control = next(t for t in table if t["bp"] == r["bp"] and t["arm"] == "sham")
            equal(score-float(control["mean_accuracy"]), r["paired_lift_gap"])
            equal(hits/n-float(control["rate"]), r["paired_flag_rate_gap"])
    print("Confirmed seven rows of counts, Wilson intervals, edits, accuracy, lifts and gaps.")


if __name__ == "__main__":
    confirm(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None)
