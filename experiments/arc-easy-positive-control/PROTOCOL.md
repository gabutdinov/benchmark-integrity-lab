# ARC-Easy positive control | analysis plan

## Record of recovery

The original local workspace did not persist across an interruption before simulation. The retained design, seed schedule, decision rule, replay plan and independent verifier were used to restore this plan. The original design seal was recorded as a7a363aa546246fabd46ba4fffbf98df7339f492096e10f9b577dc107f2fe119. That manifest cannot be reconstructed byte for byte. The exact padding construction and implementation below are fixed in this new local snapshot before the first real trial. The baseline was already described publicly as near chance. This is a local commitment, without public preregistration or a trusted timestamp.

## Question and endpoint

How often does one preselected length diagnostic flag a controlled shortcut on a copy of the fixed ARC-Easy test split? Use the installed adapter and scanner from the commit in config.json with lm-eval 0.4.13. Use the trusted local Parquet ARC profile only. Reject checksum, version, profile, label or scorable-row discrepancies. No models or split modifications on disk.

Use only metrics.length_window. A candidate of normalized character length a receives one point for each other option of length b with a/2 ≤ b ≤ 3a/2. Among tied winners give the gold option reciprocal tie credit if present and zero otherwise. Average credit across rows. Subtract the mean of 1/k over the same rows. Flag iff the unrounded lower endpoint of the scanner's two-sided 95% percentile interval for this lift is strictly above zero. Use its default 2,000 paired resamples by normalized prompt group and seed 17 throughout. This study supplies the flag rule. The scanner reports a descriptive interval without a built-in alarm at this threshold. Do not search across rules or cutoffs.

## Arms and invariants

* Score the original split once. Preserve all 2,376 rows including non-four-choice items. Freeze item order, prompts, labels, answer keys, choice order and counts. Original text stays an exact prefix.
* At each q of 1%, 2.5% and 5%, run 200 independent replicates. Generate two length-n vectors in order from NumPy PCG64 seeded with SeedSequence([20261229, q in basis points, zero-based replicate]). Select rows with first draw < q. Use the identical mask for both arms. In target edits designate gold. In matched sham edits designate floor(second draw × k) even when it hits gold. These controls retain the unedited background.
* For each selected item set u = ceil((maximum normalized length + 2)/3). Pad every choice using one space and visible middle dots to normalized lengths 5u for the designated centre, 3u for the next option cyclically, and 7u for all others. Check actual lengths, distinct texts and unique designated winner. Unselected items remain unchanged. Do not discard already correct items. The deterministic edit tests this specific statistic and may affect other diagnostics. It is deliberately artificial.
* For a fully randomized negative control use q = 100%, 400 fresh replicates under the same seed scheme and a uniform centre on every row. Only this arm estimates a conditional synthetic null flag frequency. It does not establish a general false-positive rate.

## Analysis and verification

Report all counts, rates with two-sided 95% Wilson intervals across replicate seeds, mean edited proportion, accuracy and lift, plus paired target minus sham differences. With original lift L and mean chance C, expected target lift is (1−q)L + q(1−C), sham lift is (1−q)L, full-null lift is zero. These are conditional predictions. Replicates vary edits on the same split, with bootstrap draws fixed. Intervals are pointwise. No power claims for other mechanisms, sample sizes, tasks or models.

Export the unmodified task through the pinned adapter, reuse its validated records and call the original scanner core for every copy. Replay through public audit_task and the installed CLI for the original and replicates 0, 99 and 199 of every target, sham and full-null setting plus full-null 399. Require endpoint agreement and no exclusions. Independently reconstruct all flags and intervals from the pinned source and seed schedule. Report discrepancies before interpreting results. Save only aggregates, code and provenance.
