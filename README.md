# Benchmark Integrity Lab

**A reproducible, CPU-only audit of multiple-choice benchmark shortcuts.**

This project measures how much information about the correct answer is present in the answer options alone, without using the question. It is an exploratory dataset diagnostic, not an LLM leaderboard or a new proof that models exploit these cues.

[Explore the pilot on Hugging Face](https://huggingface.co/spaces/gabutdinov/benchmark-integrity-lab) · [See all 32 new results](experiments/expansion/README.md#scores) · [Download the expanded dashboard](https://github.com/gabutdinov/benchmark-integrity-lab/raw/refs/heads/main/docs/index.html)

## Run Benchmark Integrity Scanner

[Scanner 0.1.1](scanner/) checks a multiple-choice dataset for option-only shortcuts and exact repeats. It writes a standalone HTML report and aggregate JSON. Use a fresh Python 3.11+ environment from the repository root.

```sh
python -m pip install "./scanner[parquet]"
benchmark-integrity audit --preset qasc-validation --out qasc-report
```

Open `qasc-report/report.html` or [download the example](https://github.com/gabutdinov/benchmark-integrity-lab/raw/refs/heads/main/scanner/reports/qasc-validation/report.html). This single-split audit keeps all 926 validation rows. The expansion below uses a different duplicate filter. You can also [audit local JSONL or Parquet files offline](scanner/README.md#offline-example).

## What can you guess without seeing the question?

![The longest option beats chance by 15.36 percentage points on TruthfulQA and 5.46 on RACE, but falls 8.20 points below chance on QASC.](docs/length.svg)

The latest audit covers **65,463 questions across 13 configurations and 19 BIG-bench subtasks**. In each case the predictor sees only properties of the answer options. The three examples above illustrate the range of outcomes.

QASC has eight choices per question. Picking the longest scored 4.30% on validation versus 12.50% chance. That led to a follow-up question. What happens if you choose an option **closest to the median length**? The rule scored 20.89% on validation and 18.28% on a separate set of 7,175 QASC training questions. Ties share credit. This is an exploratory association within one dataset.

**Try it on a CPU.** [Reproduce the QASC check](experiments/expansion/#replicate) using two small data files, or [download the aggregate scores](experiments/expansion/scores.csv). The expanded dashboard is a single HTML file that opens locally. The hosted demo currently covers the pilot.

**Contribute a replication.** [Open an issue](https://github.com/gabutdinov/benchmark-integrity-lab/issues/new) with your dataset revision, split, retained count and output. We especially welcome counterexamples and checks on new datasets. Please omit raw test questions.

## Pilot findings

A classifier trained on the public MMLU-Pro test partition was evaluated without retraining on four external benchmark configurations. Exact normalized question-stem duplicates were removed before fitting and scoring.

| Benchmark / split | Retained items | Guessing | Longest option | Length + formatting |
|---|---:|---:|---:|---:|
| ARC-Easy test | 2,364 | 25.02% | 25.62% | 26.93% |
| ARC-Challenge test | 1,167 | 25.02% | 27.36% | 23.40% |
| CommonsenseQA validation | 1,221 | 20.00% | 22.20% | 17.57% |
| OpenBookQA test | 496 | 25.00% | 35.94% | 24.98% |
| Pooled (question weighted) | 5,248 | 23.85% | 26.19% | 23.78% |

The combined model did not demonstrate consistent transfer beyond MMLU-Pro. A paired question bootstrap gives a pooled difference from the learned length-only model of −0.67 percentage points (95% interval −1.73 to +0.40). See [method and limitations](docs/cross-benchmark-method.md).

Within MMLU-Pro, the source-family transfer check compared models trained on three provenance families and evaluated on a fourth, using 11,284 deduplicated items. The unweighted family-average accuracy was 17.73% for learned length and 15.00% for formatting without explicit length or whitespace features. Formatting-only underperformed length in all four families. The combined model scored 18.24% with mixed improvements across groups. A separate earlier random-holdout gain of 2.12 percentage points compared against pick-longest does not establish cross-source transfer.

A separate, exploratory OpenBookQA check evaluated the longest-answer rule on all three splits, deduplicating across them. It scored 43.89% on train (4,697), 41.87% on validation (486), and 35.92% on test (473), against 25% chance. This length bias has been described before; this check is a replication on a pinned public revision, not a novel discovery.

## Reproduce the pilot

Python 3.11+, curl, and a CPU. Dependencies are pinned in `experiments/cross-benchmark/requirements.txt`.

```sh
cd experiments/cross-benchmark
python -m pip install -r requirements.txt
python download.py
# Verify the first five input files before fitting.
sha256sum -c <(grep -vE ' (train|validation)\.pq$' hashes.txt)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python audit.py
python check.py
sha256sum -c hashes.txt
```

For the within-MMLU-Pro diagnostics, copy the pinned MMLU parquet to a local file named `test.parquet` in `experiments/mmlu/`. Verify its SHA-256 against the MMLU entry in `hashes.txt`, then run:

```sh
cd ../mmlu
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python original.py test.parquet
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python transfer.py
```

Scores use expected credit for uniform tie-breaking, including fractional credits; the chance baseline is the mean reciprocal number of choices. See the [predefined within-MMLU protocol](experiments/mmlu/protocol.txt) and [aggregate CSVs](results/). Raw benchmark data, learned weights, and per-question scores are not included. Inputs are fetched from upstream pinned releases; upstream data terms and citations still apply.

## Scope and next steps

- Extend the common audit to more benchmark families using prespecified metrics, independent held-out datasets, and repeated shuffled-label controls.
- Keep raw accuracy and advantage over chance explicit rather than inventing a single opaque “integrity score.”
- Distinguish known artifacts, reproducible observations, and proposed mitigations.
- No language model was evaluated, so these results do not establish whether real LLMs use the cues. No generalization to a population of benchmarks is claimed.

## Prior work

- Mihaylov et al. (2018), [OpenBookQA](https://aclanthology.org/D18-1260/).
- Le Berre and Langlais, [OpenBookQA baseline analysis](https://www.iro.umontreal.ca/~felipe/bib2webV0.81/cv/papers/cai-2020-guillaume.pdf), including an earlier longest-answer baseline on OpenBookQA.
- Balepur et al. (2024), [Artifacts or Abduction](https://aclanthology.org/2024.acl-long.555/).
- Chandak et al. (2025), [Answer Matching Outperforms Multiple Choice for Language Model Evaluation](https://arxiv.org/abs/2507.02856).
- Raman et al. (2025), [Reasoning Models are Test Exploiters](https://arxiv.org/abs/2507.15337).
- [MMLU-Pro length audit](https://dev.to/munimv2/picking-the-longest-answer-scores-67-on-mmlu-pros-stem-website-biology-and-psychology-questions-3724) and [MMLU-Pro whitespace audit](https://simoneresearch.com/blog/mmlu-pro-noise-floor/).

## Project and disclosure

Maintainer: @gabutdinov. ChatGPT assisted experimental design, code preparation, execution, and documentation. These automated runs do not imply independent human validation. The results are exploratory and have not undergone peer review.
