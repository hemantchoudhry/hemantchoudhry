# Matched-seed language identification study

This study compares three models on the same language-identification dataset:

- Character TF-IDF + Multinomial Naive Bayes
- Character TF-IDF + Logistic Regression
- A PyTorch character-level CNN

## Dataset provenance and license warning

The Hugging Face dataset card describes 90,000 examples across 20 languages: 70,000 train rows and 10,000 each for validation and test. **This experiment currently loads only the official `train` split (about 70,000 rows)** and creates new stratified 80/10/10 train/validation/test partitions within those rows for each seed. The dataset's official validation and test splits are intentionally not consumed by this experiment; metrics therefore describe held-out subsets of the official training split, not the dataset's official test split. Both model pipelines record this choice in their metrics. A future benchmark should separately evaluate on the untouched official test split before making broader generalisation claims.

The dataset card's current metadata does not declare a license, and the card says licensing information is incomplete. Public accessibility does not establish unrestricted reuse rights. Before publishing, redistributing examples, or using the dataset commercially, seek clarification from the dataset owner and review the licenses of the underlying source datasets.

The experiment workflow defaults to dataset revision `e495f9af54b283111517b078926c30ad13c1e01e`. Verify this immutable revision is the intended one before each study run.

Dataset card: https://huggingface.co/datasets/papluca/language-identification

## Run

From the repository root:

```bash
pip install -r projects/multilingual-language-id-benchmark/requirements-dev.txt
pip install -r projects/neural-language-identification/requirements-dev.txt
python projects/run_language_id_comparison.py --seeds 42 43 44 --dataset-revision YOUR_HUGGING_FACE_COMMIT_SHA
```

For CPU-only training, add `--cpu`. Reduce runtime during a smoke test with `--epochs 3 --patience 2`; do not report smoke-test results as final results.

The runner creates one output folder per seed and model under `artifacts/language-id-comparison/`. It verifies that the classical and neural projects produced exactly matching train, validation, and test row-index manifests before accepting that seed's metrics. It reports each metric's mean, sample standard deviation, and individual run values in `comparison_summary.json`, plus a Markdown summary. It also writes `error_analysis.json` and `error_analysis.md`, showing accuracy by character-length bucket and the most frequent true-to-predicted language confusions for each seed/model. Pass an immutable Hugging Face dataset commit with `--dataset-revision`; leaving it out is recorded as unpinned and is not publication-grade provenance.

## Interpretation rules

- Compare test metrics only; never tune using the test partition.
- Pin and report the dataset revision, software versions, hardware, seeds, and exact command.
- Three seeds provide a basic stability check, not proof of statistical significance.
- The classical baselines currently do not use the validation partition for tuning, while the CNN uses validation macro-F1 for early stopping. State this difference when interpreting results.
- Check the dataset license and class distribution before publication.
- Do not claim a model is superior unless the measured results support that conclusion.

## Current status

The runner is committed as experiment infrastructure. No full three-seed experiment has been executed and no performance results are claimed yet.
