# Benchmark Integrity Scanner 0.1.1 verification

## Build and execution

Run from the repository root in a fresh Python 3.11+ environment. The tests use synthetic inputs. For an end-to-end public dataset check, see [the CLI example](README.md#first-audit).

```sh
python -m pip wheel --no-deps --wheel-dir dist ./scanner
python -m pip install "./dist/benchmark_integrity_scanner-0.1.1-py3-none-any.whl[parquet]"
python -m pip check
benchmark-integrity --version
python -m unittest discover -s scanner/tests -v
```

The installed console printed `0.1.1`. Its six Python modules matched the source bytes. Ruff 0.17.8 passed lint and formatting checks on all 12 Python files.

| Linux x86-64 | NumPy | PyArrow | Install | unittest |
|---|---:|---:|---|---:|
| CPython 3.11.18 | 1.26.4 | 15.0.2 | Wheel with parquet extra | 35 passed |
| CPython 3.12.16 | 2.3.5 | 25.0.1 | Wheel with parquet extra | 35 passed |
| CPython 3.12.16 | 2.3.5 | absent | Base wheel | 35 passed |
| CPython 3.12.16 | 2.5.5 | 25.0.1 | Clean `python -m pip install ".[parquet]"` | 35 passed |

Tests were run outside the source directory using each installed interpreter. The base install handled JSONL and rejected the Parquet preset with exit 2 and an installation hint before downloading. The clean source install passed `python -m pip check` and the offline demo scored 12/12. A nested JSONL exercise with explicit labels and two groups scored 3/4, reporting one invalid label. No synthetic private text, ID, group or filename appeared in its output.

## Actual CLI runs

Each preset below was run through the installed entry point with default settings, using a fresh public download and its pinned SHA-256. For QASC, only validation and train were accessed. The explicit Hub command in the README used the validation file and matched both preset outputs byte for byte. No API key or model inference was needed.

```sh
for preset in qasc-validation qasc-train mmlu-pro-test arc-easy-test arc-challenge-test openbookqa-test commonsenseqa-validation
do
  benchmark-integrity audit --preset "$preset" --out "final/$preset"
done
```

| File | Scored / input | Groups | Repeat sets / rows | Remaining unique rows |
|---|---:|---:|---:|---:|
| qasc-validation | 926 / 926 | 103 | 0 / 0 | 926 |
| qasc-train | 8,134 / 8,134 | 722 | 7 / 15 | 8,119 |
| mmlu-pro-test | 12,031 / 12,032 | 91 | 158 / 316 | 11,715 |
| arc-easy-test | 2,376 / 2,376 | 2,371 | 0 / 0 | 2,376 |
| arc-challenge-test | 1,172 / 1,172 | 1,170 | 0 / 0 | 1,172 |
| openbookqa-test | 500 / 500 | 498 | 0 / 0 | 500 |
| commonsenseqa-validation | 1,197 / 1,221 | 1,197 | 0 / 0 | 1,197 |

Exclusions were repeated normalized choice text within one MMLU-Pro row and 24 CommonsenseQA rows. No exact repeat group had conflicting keyed text. The local files were matched by SHA-256, then processed through `audit --input` using the corresponding schemas and hashes. All seven agreed with the downloads on all fields except source metadata and title. Exact file paths, full revisions and hashes are in [source.py](benchmark_integrity/source.py).

## Statistical cross-check

From `scanner/` with the pinned validation file already available locally, run

```sh
python checks/verify_qasc.py validation-00000-of-00001.parquet reports/qasc-validation/report.json
```

The cross-check imports no scanner code. It uses vectorized candidate comparisons, reconstructs each sampled set of rows, and compares the actual row means with the optimized group-sum bootstrap. It uses the same NumPy random generator and seed to check matching draws. Accuracy, lift and both interval endpoints agreed to absolute tolerance 1e-12 for all six rules below. The same check passed on the clean source install. The 3.11 local validation run also matched all 3.12 wheel metrics.

```text
chance               12.5000%  lift +0.0000 pp
longest               4.0983%  lift -8.4017 pp
shortest              3.8751%  lift -8.6249 pp
median               20.6688%  lift +8.1688 pp
length_window        28.2113%  lift +15.7113 pp
length_word_window   26.7486%  lift +14.2486 pp
Matched six scores, lifts and paired intervals.
```

## Regression and report review

Tests written before fixes exposed preset hash overrides, malformed hashes reaching download, duplicate JSON keys silently selecting a final answer, filenames in local reports, opaque group IDs being merged, trailing NULs changing the effective number of bootstrap groups, incorrect displayed version and draw counts, and uninformative no-eligible-row errors. Additional failing tests covered rank and rendered cells, a broken output symlink that could leave a partial pair of reports, and the missing small-sample caution. All are green in the final suite.

For every preset we compared the HTML's 13 ranked rows with JSON accuracy, lift, interval, support count and unique-set accuracy. We checked position totals, row balances and the covered-subset lift identity. Local Chromium 158 rendered the seven reports, explicit QASC and a synthetic nested example at widths of 320, 390, 768, 960 and 1280 pixels without external page requests or container overflow. QASC HTML and JSON were checked for verbatim source questions, fact groups and local paths. The example reports contain aggregate benchmark results only.

## Limitations

- ChatGPT/Codex assisted with implementation and verification. The cross-check uses a separate calculation but shares the source data and random generator.
- The small-sample warning uses pragmatic cutoffs below 20 groups or 1,000 draws. Passing those cutoffs cannot guarantee interval validity. Groups may share provenance. This review does not establish model behavior or benchmark validity.
- Review visible metadata and small counts before distributing any new reports. The tool is in-memory. Windows, macOS, Python 3.13+, other browsers and large-scale resource limits remain unverified.
- No data is bundled for the live checks. The supplied aggregate output is for the validation split.
