"""Read local JSONL/Parquet or download a pinned public Hub file."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

QASC_REV = "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070"
PRESETS = {
    "qasc-validation": {
        "repo": "allenai/qasc",
        "revision": QASC_REV,
        "file": "data/validation-00000-of-00001.parquet",
        "sha256": "d1ae34ae13c5fce2c55305372c203c6cdb789728d0d7e5ea2956d55bc33f40ae",
        "answer_field": "answerKey",
        "answer_type": "label",
        "group_field": "fact1",
    },
    "qasc-train": {
        "repo": "allenai/qasc",
        "revision": QASC_REV,
        "file": "data/train-00000-of-00001.parquet",
        "sha256": "b9a297b5ab55f1605c7682ffbb7042c26d7ecb9ff1e1aa5a820d4e791c8302d1",
        "answer_field": "answerKey",
        "answer_type": "label",
        "group_field": "fact1",
    },
}
PRESETS.update(
    {
        "mmlu-pro-test": {
            "repo": "TIGER-Lab/MMLU-Pro",
            "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
            "file": "data/test-00000-of-00001.parquet",
            "sha256": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
            "choices_field": "options",
            "answer_field": "answer_index",
            "answer_type": "index",
            "group_field": "src",
        },
        "arc-easy-test": {
            "repo": "allenai/ai2_arc",
            "revision": "210d026faf9955653af8916fad021475a3f00453",
            "file": "ARC-Easy/test-00000-of-00001.parquet",
            "sha256": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
            "answer_field": "answerKey",
            "answer_type": "label",
        },
        "arc-challenge-test": {
            "repo": "allenai/ai2_arc",
            "revision": "210d026faf9955653af8916fad021475a3f00453",
            "file": "ARC-Challenge/test-00000-of-00001.parquet",
            "sha256": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
            "answer_field": "answerKey",
            "answer_type": "label",
        },
        "openbookqa-test": {
            "repo": "allenai/openbookqa",
            "revision": "388097ea7776314e93a529163e0fea805b8a6454",
            "file": "main/test-00000-of-00001.parquet",
            "sha256": "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
            "question_field": "question_stem",
            "answer_field": "answerKey",
            "answer_type": "label",
        },
        "commonsenseqa-validation": {
            "repo": "tau/commonsense_qa",
            "revision": "94630fe30dad47192a8546eb75f094926d47e155",
            "file": "data/validation-00000-of-00001.parquet",
            "sha256": "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660",
            "answer_field": "answerKey",
            "answer_type": "label",
        },
    }
)


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def hf_url(repo, revision, file):
    if (
        not isinstance(repo, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or any(x in (".", "..") for x in repo.split("/"))
    ):
        raise ValueError("HF dataset must be owner/name")
    if not isinstance(revision, str) or not re.fullmatch(
        r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", revision
    ):
        raise ValueError("HF revision must be a full immutable commit SHA")
    if (
        not isinstance(file, str)
        or not file
        or any(seg in ("", ".", "..") for seg in file.split("/"))
        or "\\" in file
        or not file.endswith((".parquet", ".jsonl"))
    ):
        raise ValueError("Specify a relative .parquet or .jsonl file path")
    return (
        "https://huggingface.co/datasets/"
        + quote(repo, safe="/")
        + "/resolve/"
        + revision
        + "/"
        + quote(file, safe="/")
    )


def download(url, path, max_bytes=512 * 1024 * 1024):
    total = 0
    with urlopen(url, timeout=120) as response, open(path, "wb") as f:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    "Download exceeds 512 MiB limit; use a smaller file or local input"
                )
            f.write(chunk)


class DuplicateKey(ValueError):
    pass


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKey
        result[key] = value
    return result


def _invalid_number(_):
    raise ValueError("Invalid JSON number")


def require_parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ValueError(
            'Parquet requires PyArrow. From scanner/ run python -m pip install ".[parquet]"'
        ) from None
    return pq


def read_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(
                        line, object_pairs_hook=_object, parse_constant=_invalid_number
                    )
                except DuplicateKey:
                    yield None, "duplicate_json_key"
                except (ValueError, RecursionError):
                    yield None, "malformed_json"
                else:
                    yield record, None
    elif path.suffix == ".parquet":
        pq = require_parquet()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                yield row, None
    else:
        raise ValueError("Input must be a .jsonl or .parquet file")
