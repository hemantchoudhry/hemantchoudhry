# Multilingual Language Identification Benchmark

A reproducible baseline study for language identification from short text. This project compares character n-gram TF-IDF features with two classical classifiers:

- Multinomial Naive Bayes
- Logistic Regression

**Status: scaffold / initial implementation.** No benchmark scores are claimed here. Run the experiment locally, inspect the generated metrics, and document the results before presenting this as completed research.

## Research questions

1. How well do character n-grams identify language from short text?
2. Does Logistic Regression outperform Multinomial Naive Bayes on the same split and features?
3. Which language pairs are most frequently confused?
4. How does performance change when texts are short?

## Dataset

The script loads the `papluca/language-identification` dataset from Hugging Face Datasets. Supply `--dataset-revision` with an immutable dataset commit SHA for reproducible published runs; otherwise the dataset revision is unpinned. Check the dataset card and its license/terms before reuse or redistribution. The script expects a text column named `text` and a label column named `labels`, `label`, or `language`.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/benchmark.py --random-state 42 --dataset-revision YOUR_HUGGING_FACE_COMMIT_SHA
```

The run writes the following to `artifacts/`:

- `metrics.json`: accuracy, macro-F1, weighted-F1, and per-class report
- `*_confusion_matrix.csv`: class-by-class confusion counts
- `*_test_predictions.csv`: text, true/predicted labels, confidence score and correctness flag
- `split_indices.json`: exact row indices for the shared stratified 80/10/10 split
- `naive_bayes.joblib` and `logistic_regression.joblib`: fitted pipelines

Do not commit large generated model files or dataset files unless there is a clear reason and the license permits it.

## Tests and continuous integration

Install development dependencies and run the offline unit tests (no dataset download required):

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub Actions runs these tests when this project changes in a push or pull request.

## Experiment record

Use [EXPERIMENT_LOG_TEMPLATE.md](EXPERIMENT_LOG_TEMPLATE.md) to record the dataset revision, environment, exact command, results, error analysis, and limitations for every reported experiment.

## Methodology

- A deterministic stratified 80/10/10 split is generated; both classical models train on the 80% training partition and are evaluated on the 10% test partition. The 10% validation partition is reserved for model-selection extensions.
- The same two-stage split algorithm, seed, normalized text and dataset row order are used by the companion PyTorch project. Compare the generated `split_indices.json` files before treating the experiments as directly comparable.
- TF-IDF is fitted inside each scikit-learn pipeline, so vocabulary learning happens only on training data.
- Character n-grams are used because they capture useful spelling and morphology patterns across languages.
- Macro-F1 is reported alongside accuracy to expose uneven performance across classes.
- A fixed random seed makes the split reproducible.

## Limitations and next experiments

- One random split does not establish statistical significance. Add repeated stratified evaluation or cross-validation.
- Dataset performance may not transfer to noisy social-media text, code-switching, transliteration, or very short inputs.
- The dataset's class distribution and licensing must be checked and reported.
- Add an ablation study for word n-grams vs character n-grams, then inspect the largest confusion pairs.
- The companion neural project uses the same split algorithm and writes its own `split_indices.json` manifest; verify the manifests match for each seed before comparing models.

## Evidence policy

Record the exact dataset revision, package versions, command, and generated metrics in your experiment notes. Never add accuracy claims to this README until they come from a fresh, reproducible run.

## Test-set prediction exports

Each fitted baseline also writes a `<model>_test_predictions.csv` file containing the input text, true label, predicted label, maximum predicted class probability, and correctness flag. Use this file to inspect systematic errors; confidence is a model score, not a calibrated probability unless calibration is separately evaluated.
