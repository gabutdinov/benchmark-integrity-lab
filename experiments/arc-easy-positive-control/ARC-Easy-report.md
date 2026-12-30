# When does a length shortcut trigger a flag on ARC-Easy?

**Positive control · 29 December 2026 · [Question in lm-evaluation-harness #4926](https://github.com/EleutherAI/lm-evaluation-harness/issues/4926#issuecomment-8190774015)**

**At a 1% edit probability, 41 of 200 copies escaped the flag.** At 2.5% and 5%, all 200 copies per setting triggered it. Each edit deliberately made the correct option the unique winner under one specific length rule. A result near chance can therefore coexist with a sparse, perfectly engineered shortcut. This experiment gives no assurance about other forms of leakage.

## Detection by strength

Each run scores all 2,376 items. Edit probability is per item. The number edited varies by seed. A sham assigns the central length to a uniformly chosen option on those same rows. Lift is the scanner's average fractional accuracy minus item-specific chance. The paired gap subtracts the sham's lift on the identical set of rows. All differences are in percentage points (pp).

| Edit probability | Mean edited (range) | Mean share | Mean accuracy | Lift | Paired gap | Flags | Rate, Wilson 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 23.67 (12–41) | 0.996% | 25.875% | +0.858 pp | +0.746 pp | 159/200 | 79.5% [73.4, 84.5] |
| 2.5% | 58.815 (40–78) | 2.475% | 26.975% | +1.959 pp | +1.858 pp | 200/200 | 100% [98.1, 100] |
| 5% | 117.065 (90–145) | 4.927% | 28.819% | +3.803 pp | +3.693 pp | 200/200 | 100% [98.1, 100] |

**Unedited split.** Accuracy was 25.1242%. Option counts vary across items (7 with three choices, 2,365 with four, 4 with five). Uniform choice averages (7/3 + 2,365/4 + 4/5) / 2,376 = 25.0161%. Lift was +0.1080 pp, with a paired bootstrap interval of [−0.5556, +0.7807] pp. The rule did not flag this split. Chance accuracy and false-alarm frequency measure different things.

**Matched shams.** Reassigning the winning length uniformly, with gold eligible, produced 0/200 flags at each strength (Wilson 95% interval 0–1.88% per setting). Mean lifts were +0.112, +0.101 and +0.111 pp. Most rows keep their original lengths, so these controls do not estimate a general false-positive rate.

**Fully randomized control.** When the winning option was uniform and independent of the key on every item, **11/400 copies flagged** (2.75%, Wilson 95% interval 1.54–4.86%). Mean lift was +0.0122 pp. This estimates the false-alarm frequency for this synthetic null on this split. Only the positive tail can trigger this flag. The observed rate does not establish calibration on unedited datasets.

## What the test measures

The [original discussion](https://github.com/EleutherAI/lm-evaluation-harness/issues/4926#issuecomment-8162699707) identified `length_window`. For each option of normalized character length `a`, the [scanner](https://github.com/gabutdinov/benchmark-integrity-lab/blob/1b2eab0d2a3d1e1dff2e53d190fe2cb3f6bdb57b/scanner/benchmark_integrity/core.py#L141-L210) counts other lengths from `0.5a` through `1.5a`. Tied winners share credit. It reports a lift interval. **We defined the flag for this experiment** as an unrounded lower bound strictly above zero, using its default two-sided 95% percentile interval, 2,000 paired bootstrap draws over 2,371 normalized prompt groups and fixed seed 17. No screening across metrics or cutoffs.

For each selected row, we appended a space and visible dots to every option. We set normalized lengths to 5u for the designated centre, 3u for the next option cyclically and 7u for all others, with u large enough to preserve every original prefix. Only the centre has every other length inside its window. We checked the winner on every edit. Labels, positions, prompts, option counts and keys stay fixed. The visible padding and cyclic choice of the short option can introduce additional cues. No claim about natural writing or model behavior follows.

With chance C, original lift L and edit probability q, expected target lift is (1−q)L + q(1−C). A paired sham has expected lift (1−q)L. A 1% edit probability therefore predicts a gap of about 0.750 pp. The paired gap is less than one percentage point because even a uniform sham winner matches gold about a quarter of the time.

## Evidence boundary and reproduction

Each strength used 200 independent seed streams paired with shams. The fully randomized control used 400 more. Trials randomize edits on one fixed split. Wilson intervals quantify Monte Carlo uncertainty across seeds. They do not include new test sets, alternative shortcut mechanisms or new bootstrap seeds. Even 200/200 leaves uncertainty. A useful next check would use less conspicuous edits under a separately fixed protocol.

* [ARC-Easy test](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet), [adapter 0.1.0](https://github.com/gabutdinov/benchmark-integrity-lab/tree/1b2eab0d2a3d1e1dff2e53d190fe2cb3f6bdb57b/integrations/lm_eval), lm-eval 0.4.13 and Scanner 0.1.1. No model inference was run on ARC. The official data and upstream software stayed unchanged.
* The pinned adapter exported the original task. The unmodified scanner core evaluated all 1,601 copies including the original. All 23 preselected full replays through fresh Parquet files, public `audit_task` and the CLI agreed exactly on counts and endpoint metrics, with zero exclusions. A second implementation using analytical winners and bootstrap frequencies reproduced all decisions (maximum absolute numerical discrepancy 4.37 × 10⁻¹⁶). SciPy confirmed the Wilson intervals. Nine study tests and 54 upstream package tests passed.
* The initial working files were unavailable after an interruption before simulation. The retained design and independent verifier were used to restore the plan. A new local snapshot fixed the implementation details before the first real trial. The earlier manifest could not be reproduced byte for byte. This was not a public preregistration. The accompanying archive contains the recorded hashes, scripts, commands and all trial aggregates.

ChatGPT/Codex assisted with the design, code, runs, checks and writing. These are internal computational checks without external validation.
