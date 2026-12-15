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
python projects/run_language_id_comparison.py --seeds 42 43 44
```

For CPU-only training, add `--cpu`. Reduce runtime during a smoke test with `--epochs 3 --patience 2`; do not report smoke-test results as final results.

The runner creates one output folder per seed and model under `artifacts/language-id-comparison/`. It verifies that the classical and neural projects produced exactly matching train, validation, and test row-index manifests before accepting that seed's metrics. It then reports each metric's mean, population standard deviation, and individual run values in `comparison_summary.json`.

## Interpretation rules

- Compare test metrics only; never tune using the test partition.
- Report the dataset revision, software versions, hardware, seeds, and exact command.
- Three seeds provide a basic stability check, not proof of statistical significance.
- The classical baselines currently do not use the validation partition for tuning, while the CNN uses validation macro-F1 for early stopping. State this difference when interpreting results.
- Check the dataset license and class distribution before publication.
- Do not claim a model is superior unless the measured results support that conclusion.

## Current status

The runner is committed as experiment infrastructure. No full three-seed experiment has been executed and no performance results are claimed yet.
