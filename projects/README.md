# Machine Learning Projects

This directory contains two connected language-identification implementations and a reproducible experiment runner.

## Matched-seed language identification study

**Research question:** How do character TF-IDF classical baselines compare with a compact character-level CNN when evaluated on identical stratified partitions of the dataset's official training split?

**Data boundary:** The current experiment uses only the official 70,000-row training split, then creates seed-specific stratified 80/10/10 partitions within it. It does not use the dataset's official validation or test splits. Do not describe current metrics as official-test performance or as an evaluation over all 90,000 rows.

| Component | Method | Role |
|---|---|---|
| Baseline 1 | Character TF-IDF (2–5 grams) + Multinomial Naive Bayes | Classical baseline |
| Baseline 2 | Character TF-IDF (2–5 grams) + Logistic Regression | Classical baseline |
| Neural model | Character embedding + parallel 1D CNN kernels (3, 5, 7) | Neural comparison |

### Reproducibility controls

- Same dataset identifier and pinned dataset revision for both implementations.
- Same deterministic two-stage stratified 80/10/10 row-index split per seed.
- Explicit equality check of split manifests before metrics are aggregated.
- At least three seeds; report mean and sample standard deviation.
- Held-out test predictions exported for error analysis by text length and common language confusions.
- Package versions, Python version, platform, seed values and dataset revision recorded.

### Run the study

The GitHub Actions workflow can run the study on CPU and upload the generated reports:

[Open the manually triggered experiment workflow](https://github.com/hemantchoudhry/hemantchoudhry/actions/workflows/language-id-experiment.yml)

For local execution, follow [the study protocol](LANGUAGE_ID_STUDY.md).

### Project implementations

- [Classical language-ID benchmark](multilingual-language-id-benchmark/README.md)
- [Neural character-CNN language identifier](neural-language-identification/README.md) — includes a tested checkpoint-loading and top-k inference CLI.

### Evidence status

The code, offline unit tests, and experiment workflow are committed. The latest classical and neural GitHub Actions test runs passed. These tests validate code paths and inference utilities, not full-dataset model performance. A full three-seed training run has not yet been completed. No accuracy, F1, superiority, or generalisation claims are made until generated metrics and artifacts have been reviewed. The dataset card also leaves licensing information incomplete; review the provenance warning in the study protocol before reuse or redistribution.

This project is an experimental learning and evaluation exercise, not a peer-reviewed research result.
