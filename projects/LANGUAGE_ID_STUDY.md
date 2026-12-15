# Matched-seed language identification study

This study compares three models on the same language-identification dataset:

- Character TF-IDF + Multinomial Naive Bayes
- Character TF-IDF + Logistic Regression
- A PyTorch character-level CNN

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
