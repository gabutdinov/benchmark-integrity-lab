"""Verify that rendered cells follow the JSON values, including masked rules."""

import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from benchmark_integrity.cli import main


class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rules = {}
        self.cell = None
        self.rule = None
        self.resources = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag in {"script", "link", "img", "iframe", "object"} or "src" in attributes:
            self.resources.append(tag)
        if "data-rule" in attributes:
            self.rule = attributes["data-rule"]
            self.rules[self.rule] = {}
        if "data-value" in attributes:
            self.cell = attributes["data-value"]

    def handle_endtag(self, tag):
        self.cell = None

    def handle_data(self, data):
        if self.cell:
            self.rules[self.rule][self.cell] = data.strip()


class Report(unittest.TestCase):
    def test_rank_and_aggregate_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "data.jsonl"
            src.write_text(
                "\n".join(
                    json.dumps(
                        {"question": str(i), "choices": ["A", "bbb", "cc"], "answer": 0}
                    )
                    for i in range(4)
                )
            )
            self.assertEqual(
                main(["audit", "--input", str(src), "--out", tmp, "--bootstrap", "50"]),
                0,
            )
            parsed = Reader()
            parsed.feed((folder / "report.html").read_text(encoding="utf8"))
            data = json.loads((folder / "report.json").read_text())
            self.assertEqual(parsed.resources, [])
            m = data["metrics"]
            self.assertEqual(
                list(parsed.rules),
                sorted(
                    (k for k in m if k != "chance"),
                    key=lambda k: (-abs(m[k]["lift"]), k),
                ),
            )
            for key, cells in parsed.rules.items():
                metric = m[key]
                self.assertEqual(cells["lift"], f"{100 * metric['lift']:+.2f} pp")
                self.assertEqual(cells["accuracy"], f"{100 * metric['accuracy']:.2f}%")
                self.assertEqual(cells["support"], f"{metric['covered_n']:,}")
                self.assertEqual(
                    cells["interval"],
                    " to ".join(f"{100 * x:+.2f}" for x in metric["lift_ci95"]),
                )
