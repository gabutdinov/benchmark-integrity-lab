# Audit multiple-choice datasets on pull requests

Run the [Scanner](../README.md) separately on every added or modified JSONL or Parquet file under one directory. Review aggregate HTML and JSON before merging. No models or dataset downloads are involved.

## Add the check

1. Copy [example.yml](example.yml) to `.github/workflows/dataset-audit.yml` in the consuming repository.
2. Replace `REPLACE_WITH_REVIEWED_COMMIT_SHA` with the **full 40-character SHA** of a reviewed commit containing this action. Keep the remote `uses:` path. The template is intentionally inert until pinned.
3. Set the directory and fields to match your data. Use a separate fresh job for each schema. Start with report-only mode.

The example needs an ephemeral GitHub-hosted Ubuntu 24.04 x86-64 runner with Docker, Git and Python 3.11+. Give it only `contents: read`. Use a dedicated job without prior steps, a local checkout, caches or supplied secrets. The action handles checkout itself. The workflow listens to pull requests without a changed-path filter.

| Input | Default | Meaning |
| --- | --- | --- |
| `directory` | `datasets` | Relative subtree. Segments begin with an ASCII letter, digit or underscore and may also contain dots and hyphens. |
| `question-field`, `choices-field`, `answer-field` | `question`, `choices`, `answer` | Dotted ASCII identifiers, e.g. `item.question`. One schema per invocation. |
| `answer-type` | `index` | Zero-based integer `index`, exact `label` or normalized choice `text`. See the Scanner schema for labeled choices. |
| `group-field` | empty | Optional string or integer cluster ID field. The default groups by normalized question. |
| `fail-on` | `never` | Set to `excluded-rate` for an explicit quality gate. |
| `max-excluded-fraction` | empty | Required only with that gate. Quote a decimal from 0 to 1, up to 18 fractional digits. |

To allow up to 5% exclusions in **each** file, add these two inputs under `with` in the example.

```yaml
fail-on: excluded-rate
max-excluded-fraction: '0.05'
```

One excluded row out of 20 passes. Two fail. The check uses exact decimal comparison against the count of input records, ignoring blank JSONL lines. It scans the whole changed file. Scores, confidence intervals and lift never trigger failure.

## Read the result

| Exit code | Meaning |
| --- | --- |
| 0 | Completed within policy, including no matching changes or deletions only. |
| 1 | At least one file strictly exceeds the configured fraction. |
| 2 | Input, safety, checkout, analysis or upload failure. Takes priority over 1 even in report-only mode. |

A missing subtree is a no-op. Check the directory spelling if a change appears to be missing. A missing parent commit, empty dataset or zero scorable rows fails. Correct the schema or data and retry. For a format error, run the Scanner CLI locally on trusted data to diagnose it.

The job summary uses `file-<id>`. To match a known repository-relative path locally, use `printf '%s' 'datasets/example.jsonl' | sha256sum | cut -c1-16`. The audit wrapper omits filenames, row values and parser diagnostics from its logs. An artifact with three-day retention contains only eligible `file-<id>/report.json` and `report.html` pairs. Open HTML offline. Reports include file SHA-256 and schema names. No PR comment is posted.

The action uploads eligible pairs before applying the gate. A per-file parse failure can coexist with valid reports. An unsafe diff stops the batch before parsing. No eligible pairs means no upload. Outputs are `reports` (eligible pair count), `artifact-id` (if uploaded) and `exit-code` from the final gate. GitHub displays a generic failure for 1 and 2. See the gate log for the code. Cancellation, runner termination or a job timeout can prevent outputs.

**Small cells.** The action withholds both files when a checked count is between 1 and 9. This includes scorable rows, clusters, choice-count buckets, gold positions, covered or uncovered rows per rule, exclusion categories and duplicate or unique subsets. The per-file gate still runs. A withheld result can be common for rare signals. Aggregate statistics, hashes, status and differences between runs can still disclose information. Use this only where repository readers may see those results. This is not an anonymity guarantee.

## Trust and limits

- Pin the remote action to reviewed code. Never load the action, build scripts or Python modules from the proposed changes. Use `pull_request` only. Avoid privileged triggers, write tokens, shared runners and privileged follow-up jobs consuming artifacts. Review workflow changes and fork permissions before allowing runs. A contributor can edit the caller workflow. Enforce trusted workflow policy separately if the check must block merges.
- Checkout uses the event merge SHA at depth two, with no saved credentials, submodules or LFS. The host verifies the pull request ref, checked-out merge and both parents in order. A NUL-delimited Git diff from first parent to merge treats renames as delete plus add. Analysis reads regular non-executable blobs by object ID. Changed links and gitlinks under the data root, LFS pointers, unsafe dataset names and invalid UTF-8 paths fail closed.
- Checkout, the trusted image build and upload need network access. The image uses a digest-pinned Python base and hash-checked binary wheels. Each offline worker receives one blob on stdin and validated schema arguments. It runs as UID 65532 with no network, capabilities, workspace mounts, Docker socket, runner tokens or workflow files. The host checks the source digest, top-level schema and counts, then renders HTML using trusted code.
- Up to 10 files, 16 MiB per blob, 50,000 physical JSONL lines (including blanks) or Parquet rows and a 4 MiB raw diff across the repository. Per worker, allow 120 seconds, 1 CPU, 1 GiB RAM, 48 processes and a 64 MiB temporary filesystem on a read-only root. Compressed data can exhaust these limits. Checkout itself and image preparation run outside these per-worker bounds. The example has a 20-minute job timeout.

## Local verification

From the trusted repository root on Linux x86-64 with Docker and Python 3.12, use a disposable environment.

```sh
python3.12 -m venv /tmp/bis-action-venv
. /tmp/bis-action-venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r scanner/action/requirements.txt
python -m pip install ./scanner PyYAML
python -m unittest discover -s scanner/action/tests -v
```

The suite uses synthetic Git merges and compares the worker with the CLI. On a non-root Linux host without Docker, `BIS_TEST_LINUX=1 python -m unittest discover -s scanner/action/tests -v` uses a **test-only** CLI stand-in with user and network namespaces, Bubblewrap, a merged /usr layout and resource limits. It checks Docker arguments and exercises the real worker. It cannot verify image construction, Docker cgroups, the GitHub runner or the artifact service. Use a synthetic fork PR after pinning to check those separately.

ChatGPT/Codex assisted with design, implementation, tests and documentation.
