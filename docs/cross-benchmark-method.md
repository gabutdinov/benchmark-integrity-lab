# Do answer cues learned on MMLU-Pro transfer?
Exploratory replication, 26 December 2026. The training corpus is the public MMLU-Pro test partition. This is a diagnostic, not a leaderboard submission. No language model was evaluated.

## Reproduce
Use Python 3.11+ with curl and the versions in requirements.txt. Run from the unpacked directory.

```sh
python -m pip install -r requirements.txt
python download.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python audit.py
python check.py
sha256sum -c hashes.txt
```

The URLs pin upstream Hugging Face commits. check.py also fetches main/train and main/validation from the same OpenBookQA revision. No raw benchmark data is bundled.

## Design
Remove all occurrences of repeated question stems across the five input partitions after NFC, case folding and whitespace normalization. Semantic duplicates may remain. Fit three gradient boosting classifiers on 11,284 MMLU-Pro questions. Each candidate gets a score. Use character and word counts (length), character proportions and punctuation flags (format), or both (joint), with within-question summaries. Formatting can proxy length. No question content, answer identity, position or source enters the predictors. Ties receive expected credit under uniform selection. External tests use ARC-Easy, ARC-Challenge and OpenBookQA test plus CommonsenseQA validation. No external labels were used for fitting.

credits.csv contains fractional scores by original zero-based row. results.csv reports proportions. Delta columns subtract the named comparator from joint. Intervals are 95% paired percentile bootstraps over questions with 10,000 resamples, conditional on fitted models. Pooled estimates weight questions equally, so ARC dominates. They cannot establish transfer to a population of benchmarks. Intervals are exploratory, without multiplicity adjustment.

## Findings
Across 5,248 external items, joint scored 23.78% versus 23.85% random. Its difference from learned length was -0.67 percentage points (95% interval -1.73 to +0.40). Picking the longest option scored 26.19%, beating joint by 2.40 points. The joint model does not show a consistent advantage. The number of options and subject mix differ substantially across datasets.

## OpenBookQA follow-up
After observing the test result we checked the same longest-option rule on the other two splits. check.py independently removes all repeated normalized stems across OpenBookQA train, validation and test only. This changes the retained test rows from 496 to 473. Every question has four options. The longest choice scores 43.89% on train, 41.87% on validation and 35.92% on test versus 25% chance. openbook.csv gives bootstrap intervals for accuracy. This is evidence of an association, not proof of how LLMs select answers. Novelty has not been assessed.
