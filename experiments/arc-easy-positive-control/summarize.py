"""Validate all trial records against the frozen replay subset and summarize by arm."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from experiment import CFG, flag, inventory, require, schedule, wilson


def check_parity(rows, checks):
    keys = [(x["arm"], x["bp"], x["rep"]) for x in checks]
    require(keys == schedule(replay=True), "Replay inventory mismatch")
    for key, got in zip(keys, checks, strict=True):
        reference = rows[key]
        require(all(str(got[field]) == value for field, value in reference.items())
                and got["excluded"] == 0 and got["lm_eval"] == "0.4.13"
                and got["scanner"] == "0.1.1" and got["adapter"] == "0.1.0"
                and got["split"] == "test" and got["profile"] == "arc_easy",
                f"Adapter mismatch for {key}")


def summarize(rows):
    baseline = rows[("baseline", 0, 0)]
    original = float(baseline["lift"])
    chance = float(baseline["chance"])
    summary = []
    for bp, arm in dict.fromkeys((b, a) for a, b, _ in rows):
        if arm == "baseline":
            continue
        sample = [r for (a, b, _), r in rows.items() if (b, a) == (bp, arm)]
        for record in sample:
            require(int(record["detected"]) == flag(float(record["lo"]))
                    and float(record["chance"]) == chance
                    and int(record["n"]) == CFG["n"]
                    and math.isclose(float(record["accuracy"]) - chance, float(record["lift"]),
                                     abs_tol=1e-13), "Broken trial invariant")
        hits = sum(int(r["detected"]) for r in sample)
        lower, upper = wilson(hits, len(sample))
        q = bp / 10000
        observed = mean(float(r["lift"]) for r in sample)
        expected = (1 - q) * original + (q * (1 - chance) if arm == "target" else 0)
        edits = [int(r["edited"]) for r in sample]
        gap, diff, discordant = "", "", ""
        if arm == "target":
            controls = [rows[("sham", bp, int(r["rep"]))] for r in sample]
            require(edits == [int(r["edited"]) for r in controls], "Mismatched masks")
            gap = mean(float(r["lift"]) - float(s["lift"])
                       for r, s in zip(sample, controls, strict=True))
            diff = mean(int(r["detected"]) - int(s["detected"])
                        for r, s in zip(sample, controls, strict=True))
            discordant = sum(s["detected"] == "1" and r["detected"] == "0"
                             for r, s in zip(sample, controls, strict=True))
        summary.append(dict(arm=arm, bp=bp, trials=len(sample), flags=hits,
                            rate=hits / len(sample), wilson_low=lower, wilson_high=upper,
                            mean_edited=mean(edits), min_edited=min(edits), max_edited=max(edits),
                            mean_fraction=mean(edits)/CFG["n"],
                            mean_accuracy=mean(float(r["accuracy"]) for r in sample),
                            mean_lift=observed, expected_lift=expected,
                            mean_change_from_original=observed-original,
                            paired_lift_gap=gap, paired_flag_rate_gap=diff,
                            sham_only_flags=discordant))
    return summary


def main(directory):
    rows = inventory(directory / "trials.csv")
    checks = json.loads((directory / "parity.json").read_text())
    check_parity(rows, checks)
    print(f"Exact agreement on {len(checks)} adapter replays.")
    summary = summarize(rows)
    with (directory / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for r in summary:
        print(f"{r['arm']} {r['bp']} bp   {r['flags']}/{r['trials']}   "
              f"{r['rate']:.2%} [{r['wilson_low']:.2%}, {r['wilson_high']:.2%}]   "
              f"mean lift {100*r['mean_lift']:+.4f} pp")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
