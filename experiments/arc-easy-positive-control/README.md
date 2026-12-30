# Reproduce the ARC-Easy length-window experiment

Read [the results](ARC-Easy-report.md) and [the fixed plan](PROTOCOL.md). This experiment uses public source data and the unmodified [external adapter](https://github.com/gabutdinov/benchmark-integrity-lab/tree/1b2eab0d2a3d1e1dff2e53d190fe2cb3f6bdb57b/integrations/lm_eval). This directory contains no question text, answer text, row-level scores, model weights or upstream packages. The repository’s [MIT license](../../LICENSE) applies only to original work here.

The [ARC-Easy dataset card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) lists the Allen Institute for AI’s ARC data ([Clark et al., 2018](https://arxiv.org/abs/1803.05457)) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The experiment pads options on local copies only. Published results are aggregates and contain no original or edited dataset rows.

## Verify existing results

The recorded environment is Linux x86-64, CPython 3.12.16. Use Bash and uv. Run from a local copy of this directory. Install and download steps need public network access. No account, model, API key or GPU is required. The lock file lists exact installed versions of runtime dependencies outside the two local packages. It does not pin build wheels by hash.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
sha256sum -c FREEZE.sha256
sha256sum -c IMPLEMENTATION.sha256

git clone --quiet --filter=blob:none https://github.com/gabutdinov/benchmark-integrity-lab.git lab
git -C lab checkout --quiet --detach 1b2eab0d2a3d1e1dff2e53d190fe2cb3f6bdb57b
uv venv --python 3.12.16 .venv
source .venv/bin/activate
uv pip install -r requirements.lock 'lab/scanner[parquet]' lab/integrations/lm_eval
uv pip check
curl -fLsS 'https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet' -o arc.parquet
echo '4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177  arc.parquet' | sha256sum -c -

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -v
python -B oracle.py arc.parquet out/trials.csv
python -B lab/integrations/lm_eval/examples/audit_local.py \
  --profile arc_easy --parquet arc.parquet --out original-check
python -B confirm.py out original-check
```

`oracle.py` reconstructs all 1,601 results from original lengths, analytical injected winners and independent bootstrap count weights. It does not import the scanner, adapter or edit code. It uses the same random generator specification to reproduce the seed schedule. `confirm.py` checks the aggregate table against trial rows, recomputes Wilson limits with SciPy and compares the original adapter example. Keep Python assertions enabled. The original report directory must be new.

## Run all arms from scratch

Use a fresh output directory. Lower `--workers` if memory is constrained. Five processes ran the full scanner core in the recorded experiment. Per-trial random streams are keyed by treatment probability and replicate, independent of worker count. The physical Parquet replay can run concurrently with simulation once the output directory exists.

```bash
mkdir rerun
python -B experiment.py arc.parquet rerun --workers 5 --mode simulate
python -B parquet_replay.py arc.parquet rerun/parity.json
python -B oracle.py arc.parquet rerun/trials.csv
python -B summarize.py rerun
python -B confirm.py rerun original-check
cmp out/trials.csv rerun/trials.csv
cmp out/parity.json rerun/parity.json
cmp out/summary.csv rerun/summary.csv
```

The recorded replay uses newly built Parquet copies and fresh task objects. Use the two explicit commands above. The driver's optional in-memory replay is a different convenience path. Avoid running it into the same output directory. After fetching, the programs set the dataset libraries to offline mode. Temporary inputs are removed on normal exit or a handled error. As with any process writing temporary data, use a private working directory and clear temporary storage after a hard kill.

Exact byte matches are intended for the recorded stack. For other builds inspect any differences in floating point, row order, versions or hashes. Do not change the threshold, discard a failed replicate or round an endpoint to get agreement. The main run verifies source digests and selected package versions. CSV rates, accuracies, lifts and interval endpoints use fractions. Counts and basis points have separate fields.

## Files and checks

* `config.json` stores the exact data URL, digest, versions, seed schedule and endpoint. `FREEZE.sha256` and `FROZEN_UTC.txt` record the recovered design before simulation. `IMPLEMENTATION.sha256` covers the main driver, edit tests and dependency list. Replay and analysis helpers were completed during computation. `SHA256SUMS` covers the final files excluding itself.
* `out/trials.csv` holds one aggregate per copy including the original. `bp` is the injection probability in basis points, `rep` is zero-based, `edited` is the number of selected items, and `lo` and `hi` are the lift interval. `detected` is the study's strict rule. Row-level data are never included.
* `out/parity.json` contains 23 audited aggregates, adapter versions and SHA-256 hashes of transformed inputs. `out/summary.csv` holds the seven randomized conditions. Paired gaps are target minus matched sham. Empty fields indicate that no such pair applies.
* The additional pinned upstream tests run with `python -B -m unittest discover -s lab/scanner/tests` and `python -B -m unittest discover -s lab/integrations/lm_eval/tests`.
* ChatGPT/Codex assisted with the design, implementation, execution, checks and writing. No upstream implementation was modified. This package makes no claim of external review or endorsement.
