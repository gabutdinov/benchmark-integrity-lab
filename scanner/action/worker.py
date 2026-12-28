"""Container entry point. Only a local blob and validated schema flags enter."""

import contextlib
import io
import os
import sys
import tempfile
from itertools import islice
from pathlib import Path

from benchmark_integrity.cli import main as scan


def run():
    if os.geteuid() == 0:
        return 2
    kind, *schema = sys.argv[1:]
    if kind not in ("jsonl", "parquet"):
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / ("input." + kind)
        out = Path(tmp) / "result"
        with src.open("xb") as dst:
            while chunk := sys.stdin.buffer.read(1 << 20):
                dst.write(chunk)
        if kind == "parquet":
            import pyarrow.parquet as pq

            count = pq.ParquetFile(src).metadata.num_rows
        else:
            with src.open(encoding="utf-8", newline=None) as f:
                count = sum(1 for _ in islice(f, 50_001))
        if not 1 <= count <= 50_000:
            return 2
        with contextlib.redirect_stdout(io.StringIO()):
            code = scan(["audit", "--input", str(src), "--out", str(out), *schema])
        if code:
            return 2
        sys.stdout.buffer.write((out / "report.json").read_bytes())
    return 0


if __name__ == "__main__":
    sys.exit(run())
