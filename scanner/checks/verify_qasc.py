"""Cross-check the pinned validation report without importing the scanner.

Usage: python checks/verify_qasc.py validation.parquet report.json
Reads local files only, emits aggregate numbers only. Requires NumPy and PyArrow.
"""

import json
import sys
import unicodedata
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SHA = "d1ae34ae13c5fce2c55305372c203c6cdb789728d0d7e5ea2956d55bc33f40ae"


def verify(source, report):
    if (
        sha256(source.read_bytes()).hexdigest() != SHA
        or report["source"]["sha256"] != SHA
    ):
        raise ValueError("Expected the pinned QASC validation file and matching report")
    records = pq.read_table(
        source, columns=["choices", "answerKey", "fact1"]
    ).to_pylist()
    if (
        len(records),
        report["n"],
        report["clusters"],
        report["resamples"],
        report["seed"],
    ) != (926, 926, 103, 2000, 17):
        raise ValueError("Expected the default QASC validation audit")
    names = (
        "chance",
        "longest",
        "shortest",
        "median",
        "length_window",
        "length_word_window",
    )
    groups = defaultdict(list)
    for r in records:
        texts = [
            " ".join(unicodedata.normalize("NFC", s).split())
            for s in r["choices"]["text"]
        ]
        key = r["choices"]["label"].index(r["answerKey"])
        chars = np.array(list(map(len, texts)))
        words = np.array([len(t.split()) for t in texts])
        # Including the diagonal adds the same constant to each candidate's support.
        within = (chars[None, :] >= 0.5 * chars[:, None]) & (
            chars[None, :] <= 1.5 * chars[:, None]
        )
        both = within & (np.abs(np.subtract.outer(words, words)) <= 2)
        support = np.stack(
            [
                np.ones(8),
                chars,
                -chars,
                -abs(chars - np.median(chars)),
                within.sum(1),
                both.sum(1),
            ]
        )
        winners = support == support.max(axis=1, keepdims=True)
        groups[r["fact1"]].append(winners[:, key] / winners.sum(axis=1))
    blocks = [np.array(groups[k]) for k in sorted(groups)]
    if len(blocks) != 103:
        raise ValueError("Unexpected fact counts")
    means = np.vstack(blocks).mean(0)
    rng = np.random.default_rng(17)
    # Direct row concatenation checks the optimized cluster-sum implementation.
    draws = [
        np.vstack([blocks[j] for j in rng.choice(103, 103)]).mean(0) - 1 / 8
        for _ in range(2000)
    ]
    bands = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, name in enumerate(names):
        m = report["metrics"][name]
        np.testing.assert_allclose(
            [m["accuracy"], m["lift"], *m["lift_ci95"]],
            [means[j], means[j] - 1 / 8, *bands[:, j]],
            atol=1e-12,
            rtol=0,
        )
        print(f"{name:20} {means[j]:.4%}  lift {100 * (means[j] - 1 / 8):+.4f} pp")
    print("Matched six scores, lifts and paired intervals.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf8")))
