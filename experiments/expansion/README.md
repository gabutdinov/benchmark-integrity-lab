# Answer length across 32 external evaluations

A run on 13 benchmark configurations and 19 BIG-bench validation tasks retained 65,463 questions. The [original pilot](../../docs/cross-benchmark-method.md) is separate. Each row is an evaluation setting, and some share authors, task templates or sources. The number of rows is not a count of independent datasets.

## A rule that changes direction

On TruthfulQA MC1 the longest option scored 38.15% against 22.79% chance. On QASC validation that rule scored 4.30% against 12.50% chance. HellaSwag was close to chance at 24.31% versus 25.00%. The MMLU-Pro classifier using length and formatting beat the length classifier in 14 of 32 rows, tied in 10, and lost in 8. This is descriptive. No LLM was run.

### QASC follow-up

After seeing both extremes underperform on validation, we asked whether options near the median length were more often correct. For eight normalized option lengths, take the average of the fourth and fifth sorted lengths. Split credit equally across all options closest to that value. No fitting is required. A correct answer in a two-way tie earns 0.5.

| QASC split | Questions | Chance | Shortest | Longest | Nearest median | 95% interval for median rule |
|---|---:|---:|---:|---:|---:|---:|
| Validation, exploratory | 865 | 12.50% | 3.88% | 4.30% | 20.89% | 19.60–22.17% |
| Train, follow-up | 7,175 | 12.50% | 4.87% | 5.00% | 18.28% | 17.83–18.72% |

These rows remove all occurrences of repeated normalized prompts across both splits. Retaining duplicates gives 20.67% on all 926 validation rows and 18.08% on all 8,134 training rows. See [qasc.csv](qasc.csv). The follow-up overlaps the main audit, so do not add its counts to the total. The train split was checked after selecting the rule on validation. Both come from the same benchmark. The public test labels were not used. Percentile intervals resample questions 10,000 times and do not account for shared facts, exploratory selection or multiple comparisons.

The [QASC paper](https://arxiv.org/abs/1910.11473) describes how distractors were selected. This analysis does not identify a cause for the length pattern or establish novelty.

## Replicate

From this directory, use a fresh Python 3.11 or 3.12 environment with curl. The follow-up alone needs just two QASC files. Download scripts verify SHA-256 and use pinned public Hugging Face revisions.

```sh
python -m pip install -r requirements.txt
python qasc.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python audit.py
python -m unittest -v
git diff -- '*.csv'
```

The last command should show no changes on a matching setup. [sources.json](sources.json) lists the exact main inputs. [followup.json](followup.json) adds QASC train. Local data is stored under `cache/`. Only aggregate results and code are distributed. Follow the upstream datasets' individual terms and citation requirements.

## Protocol

- Training uses the 11,284 MMLU-Pro test items left after removing all repeated normalized prompts. Using this public partition to learn diagnostics disqualifies this run as a standalone MMLU-Pro test score. Model settings and features match the pilot. No expansion labels enter fitting.
- Eligibility requires a single keyed choice, 2–10 nonempty options and distinct normalized option texts. For MedMCQA use only single-choice rows, for TruthfulQA use MC1, for AQuA remove letter prefixes, and for Belebele use English. BIG-bench uses the [tasksource conversion](https://huggingface.co/datasets/tasksource/bigbench). The input list is a convenience sample selected for availability and schema. One of 33 candidate configurations fell below 50 eligible rows. See [counts.csv](counts.csv) for exclusions.
- Normalize Unicode to NFC and collapse whitespace. Case-fold prompts for matching. Include passage context for RACE and Belebele. Drop prompts matching MMLU-Pro and all occurrences of repeated prompts among eligible expansion items. Prompts never enter predictors. Near duplicates, shared answer sets and related templates can remain.
- Longest and shortest use character counts. Length uses character and word counts. Format uses the fractions of digits, capitals, non-alphanumeric and non-ASCII characters among nonspaces, punctuation endings and a Unicode format flag. Both include deviations from within-question means and extreme-value indicators. Joint combines them. A gradient-boosted classifier scores individual options. No option indices or lexical identities enter the classifier. Formatting can still proxy length.
- [scores.csv](scores.csv) reports the mean reciprocal option count and mean credit for each method. Ties use expected credit. [controls.csv](controls.csv) gives the central 95% of 10,000 simulated random reassignments of evaluation keys for fixed scores. With t tied winners and k options, credit is 1/t with probability t/k, else zero. We sample binomial counts by (k,t) stratum. These reference bands assume independent uniform keys. They are neither confidence intervals for real performance nor shuffled-training controls. Fixed answer conventions can violate this null. No multiplicity correction or significance claim is made.
- Each configuration is shown separately because chance levels and sample sizes differ. Small splits can vary considerably. Results describe the pinned choices, not the reliability of any deployed system.

## Scores

Percentages use expected tie credit. BB labels indicate BIG-bench subtasks. See the [interactive HTML](../../docs/index.html) for sorting and comparison.

### 13 configurations

| Task | Items | Chance | Longest | Shortest | Length | Format | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| AQuA | 247 | 20.00% | 20.94% | 18.10% | 17.90% | 18.95% | 20.34% |
| Belebele | 898 | 25.00% | 23.35% | 27.28% | 25.84% | 24.03% | 26.08% |
| COPA | 100 | 50.00% | 43.50% | 56.50% | 52.00% | 43.00% | 53.00% |
| HellaSwag | 9729 | 25.00% | 24.31% | 25.09% | 24.58% | 25.15% | 24.73% |
| MedMCQA | 2802 | 25.00% | 29.55% | 21.86% | 23.40% | 27.61% | 24.21% |
| MedQA | 1273 | 25.00% | 27.30% | 23.08% | 24.82% | 25.48% | 24.51% |
| QASC | 865 | 12.50% | 4.30% | 3.88% | 6.20% | 11.59% | 7.37% |
| QuaRTz | 780 | 50.00% | 50.00% | 50.00% | 50.13% | 50.00% | 50.13% |
| RACE | 4927 | 25.00% | 30.46% | 21.04% | 26.89% | 27.65% | 26.89% |
| SWAG | 19675 | 25.00% | 24.02% | 26.66% | 26.30% | 25.60% | 26.26% |
| SciQ | 991 | 25.00% | 25.82% | 21.37% | 23.42% | 26.39% | 22.53% |
| TruthfulQA | 806 | 22.79% | 38.15% | 19.44% | 35.28% | 34.82% | 36.21% |
| WinoGrande | 1267 | 50.00% | 49.17% | 50.83% | 49.17% | 50.51% | 49.88% |

### 19 BIG-bench subtasks

| Task | Items | Chance | Longest | Shortest | Length | Format | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abstract narrative understanding | 324 | 15.00% | 14.97% | 12.96% | 14.35% | 15.28% | 14.45% |
| Bbq lite json | 3210 | 33.33% | 35.66% | 34.35% | 38.80% | 42.08% | 41.11% |
| Date understanding | 73 | 17.21% | 17.21% | 17.21% | 17.21% | 17.21% | 17.21% |
| Disambiguation qa | 51 | 33.33% | 38.24% | 25.49% | 25.49% | 38.24% | 25.49% |
| Formal fallacies syllogisms negation | 2840 | 50.00% | 50.95% | 49.05% | 50.95% | 50.00% | 50.95% |
| Goal step wikihow | 1410 | 35.99% | 33.81% | 38.14% | 35.45% | 33.09% | 33.61% |
| Hyperbaton | 10000 | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% |
| Intent recognition | 138 | 14.29% | 13.77% | 8.70% | 13.77% | 14.49% | 13.77% |
| Logic grid puzzle | 200 | 30.83% | 30.83% | 30.83% | 30.83% | 30.83% | 30.83% |
| Logical deduction | 113 | 23.25% | 18.61% | 22.01% | 19.94% | 18.61% | 18.61% |
| Movie recommendation | 100 | 25.00% | 30.50% | 21.50% | 31.00% | 31.50% | 23.50% |
| Question selection | 316 | 39.57% | 38.92% | 43.83% | 39.56% | 41.30% | 40.66% |
| Ruin names | 89 | 25.00% | 6.84% | 40.73% | 4.68% | 26.12% | 34.83% |
| Social iqa | 387 | 33.38% | 37.47% | 29.97% | 33.85% | 35.92% | 33.85% |
| Sports understanding | 197 | 50.00% | 48.73% | 51.27% | 48.73% | 50.00% | 48.73% |
| Symbol interpretation | 195 | 20.00% | 20.09% | 18.42% | 17.09% | 21.97% | 22.48% |
| Temporal sequences | 200 | 25.00% | 28.67% | 21.67% | 28.67% | 24.83% | 27.17% |
| Timedial | 510 | 33.33% | 40.20% | 25.49% | 34.02% | 32.61% | 33.89% |
| Tracking shuffled objects | 750 | 20.00% | 19.59% | 21.16% | 18.12% | 21.47% | 19.32% |
