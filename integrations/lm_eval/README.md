# Audit an lm-eval task before inference

`audit_task(task, *, out)` runs Benchmark Integrity Scanner 0.1.1 on options as rendered by a trusted, already constructed lm-eval task. It checks option-only signals and repeated choice sets. It makes no model calls and does not start an evaluation.

## Install and try it

Run from the repository root in a fresh Python 3.11+ virtual environment. This optional adapter pins [lm-eval 0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/tree/ddd67220430a2470529f25fd5c05a576ca1057a0). The standalone scanner does not depend on lm-eval.

```sh
python -m pip install ./scanner ./integrations/lm_eval
python integrations/lm_eval/examples/audit_local.py --out demo-report
```

The offline demo builds a real `ConfigurableTask` from 12 generated ARC-style rows. It prints `Scored 12/12, excluded 0`. Open `demo-report/report.html` locally. Use a new directory for each run.

## In your Python process

```python
from benchmark_integrity_lm_eval import audit_task

# task is a trusted ConfigurableTask you have already loaded.
report = audit_task(task, out="audit-results")
print(report["n"], report["excluded_rows"])
print(report["metrics"]["longest"]["lift"] * 100)  # percentage points
```

| Profile and selected split | What reaches the scanner |
|---|---|
| [arc_easy](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/tasks/arc/arc_easy.yaml) · test | Formatted prompt and the original choice text in task order. The returned index must map to the existing answer key using the actual labels, even when labels are out of order. |
| [hellaswag](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/tasks/hellaswag/hellaswag.yaml) · validation | The processed choice text after [process_docs](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/tasks/hellaswag/utils.py). The returned index must agree with the processed gold and original label. |

The adapter reads `task.eval_docs` once per audit and calls `doc_to_text`, `doc_to_choice` and `doc_to_target` once per row. The harness can also process examples when constructing the task. The prompt groups repeated stems. Rules look only at the options. Aggregates describe this split as rendered, so comparisons with deduplicated or raw-file audits may differ.

### Boundaries

- Only the two profiles above and text-only, single-input, single-gold `multiple_choice` are supported. Literal letter-only choices, ambiguous ARC labels, inconsistent keys, list targets, booleans, numeric strings returned by the target method and out-of-range indices are rejected. No fallback key is guessed. Source strings in HellaSwag are converted by the harness template before the adapter checks the returned integer.
- Unsupported profiles and inconsistent rows stop the audit. The scanner counts ordinary exclusions such as empty or repeated normalized option text, including duplicates introduced by preprocessing. No scorable rows means an error.
- Pass a loaded object, never an untrusted task definition. The adapter imports no user YAML or task files. **Task callbacks execute Python in your process.** Their network activity, logs, side effects and dataset caches are outside the adapter's control. The example uses offline mode and a temporary datasets cache.
- Use a virtual environment with both packages installed. The adapter calls the scanner via the same interpreter in isolated mode. Its private scratch JSONL is removed on success and on exceptions. Process termination or machine failure can interrupt cleanup. The result directory is staged separately and must not already exist.
- `report.json` and self-contained `report.html` are the standard scanner outputs. The returned dictionary equals the JSON. `adapter.json` adds the profile, split, versions and SHA-256 of the transformed JSONL. It is not a hash of the original dataset. Reports omit row values, identifiers and task configuration. Small aggregate cells can still identify an answer. Review before sharing.
- The scanner uses its standard seed 17 and 2,000 cluster resamples when possible. Signals are exploratory associations. They cannot establish model behavior or benchmark validity.

## Verify locally

```sh
python -m unittest discover -s integrations/lm_eval/tests -v
python -m unittest discover -s scanner/tests -v
```

The adapter tests use synthetic inputs, including a CLI oracle with manually written expected rows. The following optional commands require local copies of [ARC-Easy test](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet) and [HellaSwag validation](https://huggingface.co/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet). Follow the dataset terms. The example verifies their SHA-256 digests before loading local Parquet. It builds task objects from explicit Python settings without fetching an external task or running a model.

```sh
python integrations/lm_eval/examples/audit_local.py --profile arc_easy --parquet arc_easy.parquet --out arc-report
python integrations/lm_eval/examples/audit_local.py --profile hellaswag --parquet hellaswag.parquet --out hella-report
```

Independent integration for Benchmark Integrity Lab. ChatGPT/Codex assisted with implementation, automated checks and documentation. No upstream endorsement is implied.
