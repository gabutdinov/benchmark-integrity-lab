"""Independent aggregate check, using only stdlib, PyArrow and NumPy."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import csv
import hashlib
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def verify(path, trials):
    sha = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Unexpected ARC-Easy digest")
    raw = pq.read_table(path, columns=["question", "choices", "answerKey"])
    n = raw.num_rows
    assert n == 2376
    groups, counts, keys, credit = [], [], [], []
    for item in raw.to_pylist():
        c = item["choices"]
        g = c["label"].index(item["answerKey"])
        opts = [norm(x) for x in c["text"]]
        k = len(opts)
        assert k == len(set(opts)) == len(set(c["label"])) and all(opts)
        lengths = [len(x) for x in opts]
        scores = [sum(a <= 2 * b <= 3 * a for b in lengths) - 1 for a in lengths]
        top = max(scores)
        credit.append(float(scores[g] == top) / scores.count(top))
        counts.append(k)
        keys.append(g)
        groups.append(norm("Question: " + item["question"] + "\nAnswer:").casefold())
    assert Counter(counts) == {3: 7, 4: 2365, 5: 4}
    k = np.asarray(counts)
    gold = np.asarray(keys)
    original = np.asarray(credit)
    chance = 1.0 / k
    reference = math.fsum(chance) / n
    lookup = {s: j for j, s in enumerate(sorted(set(groups)))}
    group = np.array([lookup[s] for s in groups])
    m = len(lookup)
    draws = np.random.default_rng(17).integers(0, m, size=(2000, m))
    freq = np.empty((2000, m), dtype=np.float64)
    for i, sample in enumerate(draws):
        freq[i] = np.bincount(sample, minlength=m)
    del draws
    denominator = freq @ np.bincount(group, minlength=m).astype(float)
    weights = freq[:, group] / denominator[:, None]
    del freq
    records = {}
    with trials.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["arm"], int(r["bp"]), int(r["rep"]))
            if key in records:
                raise ValueError(f"Duplicate trial {key}")
            records[key] = r
    expected = [("baseline", 0, 0)]
    expected += [(a, b, r) for b in (100, 250, 500)
                 for r in range(200) for a in ("target", "sham")]
    expected += [("null", 10000, r) for r in range(400)]
    if len(records) != 1601 or set(records) != set(expected):
        raise ValueError("Trial inventory differs from frozen design")
    maximum_error = 0.
    borderline = 0
    for start in range(0, len(expected), 100):
        batch = expected[start:start + 100]
        scores = np.empty((n, len(batch)))
        for j, key in enumerate(batch):
            arm, bp, rep = key
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261229, bp, rep])))
            chosen = rng.random(n) < bp / 10000
            center = np.floor(rng.random(n) * k).astype(int)
            scores[:, j] = original
            scores[chosen, j] = 1 if arm == "target" else center[chosen] == gold[chosen]
            r = records[key]
            if (int(r["n"]), int(r["clusters"]), int(r["edited"])) != (
                    n, m, int(chosen.sum())):
                raise ValueError(f"Incorrect counts {key}")
        bootstrap = weights @ (scores - chance[:, None])
        bootstrap.sort(axis=0)

        def boundary(p):
            pos = (len(bootstrap) - 1) * p
            i = math.floor(pos)
            return bootstrap[i] + (pos - i) * (bootstrap[i + 1] - bootstrap[i])

        lower, upper = boundary(.025), boundary(.975)
        for j, key in enumerate(batch):
            r = records[key]
            accuracy = math.fsum(scores[:, j]) / n
            checks = dict(accuracy=accuracy, chance=reference,
                          lift=accuracy - reference, lo=lower[j], hi=upper[j])
            for field, value in checks.items():
                observed = float(r[field])
                if not math.isclose(value, observed, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"{key}: {field} differs from oracle")
                maximum_error = max(maximum_error, abs(value - observed))
            flag = int(r["detected"])
            if flag != int(float(r["lo"]) > 0):
                raise ValueError(f"{key}: incorrect endpoint decision")
            if abs(lower[j]) <= 1e-12:
                borderline += 1
                # The original draw order resolves sign only at a numerical boundary.
                totals = np.bincount(group, weights=scores[:, j] - chance, minlength=m)
                sizes = np.bincount(group, minlength=m)
                order = np.random.default_rng(17).integers(0, m, size=(2000, m))
                # Replicate the scanner's order of addition across draws.
                arr = totals[order][:, :, None]
                lo = np.percentile(arr.sum(axis=1).ravel() / sizes[order].sum(axis=1), 2.5)
            else:
                lo = lower[j]
            if flag != int(lo > 0):
                raise ValueError(f"{key}: detection differs from oracle")
    print(f"Verified {len(records)} trials, {n} rows, {m} groups. "
          f"Maximum absolute numeric error {maximum_error:.3g}. Borderline endpoints {borderline}.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
