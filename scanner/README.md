# Benchmark Integrity Scanner

Measure how well simple rules can pick the keyed answer from the options alone. The scanner gives an ML engineer a per-rule effect, its uncertainty, the number of affected rows and a check for exact repeats. It runs locally on a CPU and writes a self-contained HTML report plus aggregate JSON.

**Try the included [QASC report](reports/qasc-validation/report.html)** by opening it locally, or inspect the [JSON](reports/qasc-validation/report.json). No model or API key is involved.

## First audit

From `scanner/` in a fresh Python 3.11+ environment, install from this directory and run one command.

```sh
python -m pip install ".[parquet]"
benchmark-integrity audit --preset qasc-validation --out qasc-report
```

```text
Scored 926/926 rows; excluded 0.
Reports: qasc-report/report.json and qasc-report/report.html
```

Open `qasc-report/report.html`. Each row compares a fixed rule with uniform guessing on the same questions. The largest observed absolute differences come first. A negative sign means less accuracy than uniform guessing. Check support before interpreting any marker, then check whether the pattern survives removal of repeated sets.

| QASC validation · 926 rows | Expected accuracy | Lift (pp) | 95% interval for lift (pp) |
|---|---:|---:|---:|
| Uniform choice | 12.50% | 0.00 | — |
| Character window | 28.21% | +15.71 | +13.87 to +17.56 |
| Character and word windows | 26.75% | +14.25 | +12.33 to +16.17 |
| Shortest | 3.88% | −8.62 | −9.63 to −7.52 |
| Longest | 4.10% | −8.40 | −9.38 to −7.28 |
| Nearest median | 20.67% | +8.17 | +6.96 to +9.34 |

**Interpretation matters.** QASC informed the window rules. These exploratory associations cannot establish model behavior, benchmark validity or a causal effect. Each split is audited separately. The [earlier expansion](https://github.com/gabutdinov/benchmark-integrity-lab/tree/0ba15f87595f40740ee5c6b6b102a7c3439b7abc/experiments/expansion) applied broader prompt filters and retained 865 validation rows for its main QASC result. Here all 926 are included, even when stems recur with different options. There are 103 distinct `fact1` groups.

## Offline example

For JSONL alone, `python -m pip install .` is enough. After installation, no network access is needed for local inputs. The demo generates 12 synthetic rows with a deliberate length pattern.

```sh
python examples/make_demo.py > demo.jsonl
benchmark-integrity audit --input demo.jsonl --out demo-report
```

The default input is one UTF-8 JSON object per nonblank line, or one record per Parquet row. Provide a nonempty string `question`, a list of 2–100 distinct strings in `choices` and a zero-based integer `answer`. The demo illustrates this shape. To map nested fields and a provenance group, use a command like

```sh
benchmark-integrity audit --input my-data.jsonl --out my-report \
  --question-field item.prompt --choices-field item.options \
  --answer-field key --answer-type label --group-field meta.source
```

- `--answer-type index` accepts zero-based integers. Boolean and missing keys are invalid.
- `label` uses A–Z for plain lists of up to 26 choices. For explicit labels use an object with parallel `text` and `label` arrays. Labels are unique, nonblank strings matched exactly.
- `text` matches the normalized keyed text to exactly one normalized choice. Question and option text use Unicode NFC with collapsed whitespace. Only question stems are case-folded.
- A group field uses exact nonblank string or integer IDs. Case, surrounding spaces and type matter. Without it, groups are normalized question stems. QASC presets group by `fact1`, MMLU-Pro by `src`.
- Inspect `exclusions` for malformed JSON, duplicate JSON keys, missing fields, repeated choices or invalid labels. One reason is counted per rejected row. An incorrect index convention can still produce valid-looking rows, so check the input contract yourself.

## Pinned public files

All seven presets verify a full revision and SHA-256. See [source.py](benchmark_integrity/source.py) for the exact files and [verification](VERIFICATION.md) for counts.

`qasc-validation` · `qasc-train` · `mmlu-pro-test` · `arc-easy-test` · `arc-challenge-test` · `openbookqa-test` · `commonsenseqa-validation`

The equivalent explicit audit below uses one public file and includes its expected digest.

```sh
benchmark-integrity audit --hf allenai/qasc \
  --revision a34ba204eb9a33b919c10cc08f4f1c8dae5ec070 \
  --file data/validation-00000-of-00001.parquet \
  --sha256 d1ae34ae13c5fce2c55305372c203c6cdb789728d0d7e5ea2956d55bc33f40ae \
  --answer-field answerKey --answer-type label --group-field fact1 \
  --title qasc-validation --out qasc-custom
```

`--hf` requires a full commit SHA and a relative file path. `--sha256` is optional for custom or local files. A conflicting hash cannot override a preset. Hub requests go to the public file endpoint and its redirects without loading dataset scripts. No gated access or shard merging. Remote files are limited to 512 MiB. Rows and scores are held in memory, and compressed size can understate RAM needs. Use trusted inputs and check their licenses.

## Read the numbers

- Each row contributes equally. Uniform credit is 1 divided by the number of options on that row. Tied winners split one unit of credit. First and last are fixed positions. Gold counts preserve input order for each choice count.
- Lengths count normalized Unicode code points. The median rule minimizes distance to the numerical median. For a candidate of length *c*, the character rule counts **other** options with length from 0.5*c* through 1.5*c*, inclusive. The combined rule also requires a difference of at most two whitespace-delimited words. The largest count wins. This is an exploratory approximation motivated by [Khot et al., Appendix C](https://arxiv.org/abs/1910.11473).
- Markers cover exactly one matching option per row. They check raw leading or trailing whitespace, normalized terminal `.`, `?` or `!`, decimal digits, uppercase and Unicode format characters (Cf). Otherwise the rule falls back to uniform credit. Zero support therefore yields exactly the baseline. Compare `covered_accuracy` with `covered_chance` on the same subset.
- Intervals use the 2.5th and 97.5th percentiles of paired bootstrap lift. Each draw samples as many groups as observed, with replacement. Sum row differences across selected groups and divide by their combined row count. Defaults are 2,000 draws and seed 17. Use `--bootstrap 0` to disable or up to 10,000 draws. Fewer than two groups also yields null intervals. Few or uneven groups and small draw counts can make intervals unreliable. There is no correction for selection, multiplicity or dependence across groups.
- Exact repeat checks use normalized stem and unordered normalized options. Conflicts compare keyed text after reordering. Unique-set metrics drop **every** row from each repeated set. They do not address semantic duplicates or overlap across files.

## Automation and privacy

Exit **0** means both files were written, possibly with excluded rows. Exit **2** covers argument errors, handled input or output errors, digest mismatch and zero eligible rows. Use a fresh output directory each time. Existing reports are never replaced. Read JSON only after success. There is no automatic quality threshold.

```sh
python - <<'PY'
import json
from pathlib import Path

r = json.loads(Path("qasc-report/report.json").read_text(encoding="utf-8"))
m = r["metrics"]["length_window"]
print(r["n"], r["excluded_rows"], m["covered_n"], round(100 * m["lift"], 2))
PY
```

JSON stores proportions, including both limits in `lift_ci95`. Multiply lift by 100 for percentage points. Unsupported conditional metrics and unavailable intervals are `null`. The report records runtime versions, `requested_resamples`, actual `resamples`, seed and input hash.

Reports omit row values, group IDs and local filenames. HTML uses inline CSS and no scripts or external resources. **Review before sharing.** Small groups and position counts can reveal individual information. Hashes, field names, optional titles and public Hub paths are visible. Keep credentials and sensitive data out of metadata. Logs may include file paths. This tool provides no formal anonymity guarantee.

Run offline tests with `python -m unittest discover -s tests -v`. See [VERIFICATION.md](VERIFICATION.md) for an independent calculation path, wheel checks and limitations.

Part of [Benchmark Integrity Lab](../README.md), distributed under the [MIT license](../LICENSE). ChatGPT/Codex assisted with design, development, testing and reporting. The automated checks have not been independently replicated by a human.
