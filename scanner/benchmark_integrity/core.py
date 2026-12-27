"""Schema validation, question-blind fixed rules, and aggregate diagnostics."""

from __future__ import annotations

import string
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median

import numpy as np


class InvalidRecord(ValueError):
    """A row that does not have a single valid keyed multiple-choice answer."""


@dataclass(frozen=True)
class Schema:
    question_field: str = "question"
    choices_field: str = "choices"
    answer_field: str = "answer"
    answer_type: str = "index"
    group_field: str | None = None


@dataclass(frozen=True)
class Row:
    question: str
    options: tuple[str, ...]
    raw: tuple[str, ...]
    gold: int
    group: str | int


def normalize(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).split())


def field(obj, path):
    for k in path.split("."):
        if not isinstance(obj, dict) or k not in obj:
            raise InvalidRecord("missing_field")
        obj = obj[k]
    return obj


def parse_record(record: dict, schema: Schema) -> Row:
    q = field(record, schema.question_field)
    if not isinstance(q, str) or not normalize(q):
        raise InvalidRecord("invalid_question")
    raw = field(record, schema.choices_field)
    labels = None
    if isinstance(raw, dict):
        labels = raw.get("label")
        raw = raw.get("text")
        if (
            not isinstance(labels, (list, tuple))
            or not isinstance(raw, (list, tuple))
            or len(labels) != len(raw)
        ):
            raise InvalidRecord("invalid_choices")
        if any(not isinstance(l, str) or not l.strip() for l in labels) or len(
            set(labels)
        ) != len(labels):
            raise InvalidRecord("invalid_choice_labels")
    if (
        not isinstance(raw, (list, tuple))
        or not 2 <= len(raw) <= 100
        or any(not isinstance(x, str) for x in raw)
    ):
        raise InvalidRecord("invalid_choices")
    opts = tuple(normalize(x) for x in raw)
    if any(not x for x in opts):
        raise InvalidRecord("empty_choice")
    if len(set(opts)) != len(opts):
        raise InvalidRecord("duplicate_choice_text")
    a = field(record, schema.answer_field)
    if schema.answer_type == "index":
        if isinstance(a, bool) or not isinstance(a, int) or not 0 <= a < len(opts):
            raise InvalidRecord("invalid_answer_index")
        gold = a
    elif schema.answer_type == "label":
        if labels is None:
            if len(opts) > 26:
                raise InvalidRecord("explicit_labels_required")
            labels = list(string.ascii_uppercase[: len(opts)])
        if not isinstance(a, str) or a not in labels:
            raise InvalidRecord("invalid_answer_label")
        gold = labels.index(a)
    elif schema.answer_type == "text":
        if not isinstance(a, str) or normalize(a) not in opts:
            raise InvalidRecord("invalid_answer_text")
        gold = opts.index(normalize(a))
    else:
        raise ValueError("unknown answer type")
    question = normalize(q).casefold()
    g = question
    if schema.group_field:
        x = field(record, schema.group_field)
        if (
            isinstance(x, bool)
            or not isinstance(x, (str, int))
            or not normalize(str(x))
        ):
            raise InvalidRecord("invalid_group")
        g = x  # Explicit group IDs are opaque. Preserve type, case and whitespace.
    return Row(question, opts, tuple(raw), gold, g)


def _winner(scores, g):
    top = max(scores)
    count = sum(x == top for x in scores)
    return (1 / count if scores[g] == top else 0.0, True)


def _unique(flags, g):
    if sum(flags) == 1:
        return (float(flags[g]), True)
    return (1 / len(flags), False)


RULES = {
    "chance": "Uniform choice, per item",
    "first": "Choose first position",
    "last": "Choose last position",
    "longest": "Longest normalized character length",
    "shortest": "Shortest normalized character length",
    "median": "Nearest median character length",
    "length_window": "Most other options within ±50% of candidate character length",
    "length_word_window": "Same character window plus ±2 whitespace words",
    "unique_trailing_whitespace": "Unique raw option with trailing whitespace; otherwise uniform",
    "unique_leading_whitespace": "Unique raw option with leading whitespace; otherwise uniform",
    "unique_terminal_punctuation": "Unique option ending with .?!; otherwise uniform",
    "unique_digit": "Unique option containing a decimal digit; otherwise uniform",
    "unique_uppercase": "Unique option containing an uppercase character; otherwise uniform",
    "unique_unicode_format_control": "Unique option containing a Unicode Cf character; otherwise uniform",
}


def score_row(r: Row):
    x = list(map(len, r.options))
    w = [len(s.split()) for s in r.options]
    g = r.gold
    n = len(x)
    med = median(x)
    window = [
        sum(i != j and 2 * abs(c - x[j]) <= c for j in range(n))
        for i, c in enumerate(x)
    ]
    both = [
        sum(
            i != j and 2 * abs(c - x[j]) <= c and abs(w[i] - w[j]) <= 2
            for j in range(n)
        )
        for i, c in enumerate(x)
    ]
    return {
        "chance": (1 / n, True),
        "first": (float(g == 0), True),
        "last": (float(g == n - 1), True),
        "longest": _winner(x, g),
        "shortest": _winner([-c for c in x], g),
        "median": _winner([-abs(c - med) for c in x], g),
        "length_window": _winner(window, g),
        "length_word_window": _winner(both, g),
        "unique_trailing_whitespace": _unique([s != s.rstrip() for s in r.raw], g),
        "unique_leading_whitespace": _unique([s != s.lstrip() for s in r.raw], g),
        "unique_terminal_punctuation": _unique(
            [s.endswith((".", "?", "!")) for s in r.options], g
        ),
        "unique_digit": _unique([any(c.isdecimal() for c in s) for s in r.options], g),
        "unique_uppercase": _unique(
            [any(c.isupper() for c in s) for s in r.options], g
        ),
        "unique_unicode_format_control": _unique(
            [any(unicodedata.category(c) == "Cf" for c in s) for s in r.options], g
        ),
    }


def _intervals(scores, groups, resamples, seed):
    # Fixed-width NumPy strings discard trailing NULs and pad to the longest ID.
    ids = sorted(set(groups), key=lambda g: (isinstance(g, str), g))
    n = len(ids)
    if n < 2 or resamples == 0:
        return [None] * scores.shape[1]
    lookup = {g: i for i, g in enumerate(ids)}
    idx = np.fromiter((lookup[g] for g in groups), dtype=np.intp, count=len(groups))
    counts = np.bincount(idx)
    diffs = scores - scores[:, [0]]
    totals = np.stack(
        [
            np.bincount(idx, weights=diffs[:, j], minlength=n)
            for j in range(scores.shape[1])
        ],
        axis=1,
    )
    rng = np.random.default_rng(seed)
    draws = []
    bs = max(1, min(50, 500000 // n))
    for start in range(0, resamples, bs):
        k = min(bs, resamples - start)
        take = rng.integers(0, n, size=(k, n))
        draws.append(totals[take].sum(axis=1) / counts[take].sum(axis=1)[:, None])
    lim = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T
    return [[float(a), float(b)] for a, b in lim]


def audit(rows: list[Row], resamples: int = 2000, seed: int = 17):
    if not rows:
        raise ValueError("No scorable rows")
    if not 0 <= resamples <= 10000 or seed < 0:
        raise ValueError("invalid bootstrap settings")
    keys = list(RULES)
    scored = [score_row(r) for r in rows]
    matrix = np.array([[s[k][0] for k in keys] for s in scored])
    coverage = np.array([[s[k][1] for k in keys] for s in scored], dtype=bool)
    groups = [r.group for r in rows]
    cis = _intervals(matrix, groups, resamples, seed)
    dup = defaultdict(list)
    for i, r in enumerate(rows):
        dup[(r.question, tuple(sorted(r.options)))].append(i)
    repeats = [v for v in dup.values() if len(v) > 1]
    unique = np.array([i for v in dup.values() if len(v) == 1 for i in v], dtype=int)
    chance = float(matrix[:, 0].mean())
    metrics = {}
    for j, k in enumerate(keys):
        score = float(matrix[:, j].mean())
        n_cov = int(coverage[:, j].sum())
        metrics[k] = {
            "description": RULES[k],
            "accuracy": score,
            "lift": score - chance,
            "coverage": n_cov / len(rows),
            "covered_n": n_cov,
            "covered_accuracy": float(matrix[coverage[:, j], j].mean())
            if n_cov
            else None,
            "covered_chance": float(matrix[coverage[:, j], 0].mean())
            if n_cov
            else None,
            "lift_ci95": cis[j],
            "unique_choice_set_accuracy": float(matrix[unique, j].mean())
            if len(unique)
            else None,
            "unique_choice_set_lift": float(
                (matrix[unique, j] - matrix[unique, 0]).mean()
            )
            if len(unique)
            else None,
        }
    pos = {}
    for r in rows:
        n = len(r.options)
        bucket = pos.setdefault(str(n), {"n": 0, "gold_counts": [0] * n})
        bucket["n"] += 1
        bucket["gold_counts"][r.gold] += 1
    return {
        "position_distribution": pos,
        "n": len(rows),
        "clusters": len(set(groups)),
        "requested_resamples": resamples,
        "resamples": resamples if cis[0] is not None else 0,
        "seed": seed,
        "option_counts": dict(sorted(Counter(len(r.options) for r in rows).items())),
        "duplicates": {
            "groups": len(repeats),
            "rows": sum(map(len, repeats)),
            "conflicting_gold_groups": sum(
                len({rows[i].options[rows[i].gold] for i in v}) > 1 for v in repeats
            ),
        },
        "unique_choice_set_n": len(unique),
        "metrics": metrics,
    }
