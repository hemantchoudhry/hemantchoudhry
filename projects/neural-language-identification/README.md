# Neural Language Identification with a Character CNN

A compact PyTorch research exercise that learns language-specific orthographic patterns directly from characters. It is a neural counterpart to the classical TF-IDF + Naive Bayes / Logistic Regression benchmark in the sibling project.

**Status: implementation scaffold; no trained result is claimed.** Train, evaluate, inspect, and understand the model before presenting this as completed work.

## Model

- Character embedding layer (64 dimensions)
- Parallel 1D convolutions with kernel widths 3, 5, and 7
- GELU activations and global max pooling
- Concatenated pooled features, dropout, and a linear classifier
- AdamW, cross-entropy loss, gradient clipping, and validation macro-F1 early stopping

This tests whether local character patterns at different widths can discriminate languages. It is not a transformer.

## Data protocol

The default dataset is papluca/language-identification from Hugging Face Datasets. Review its dataset card and license before reuse. Supply `--dataset-revision` with an immutable dataset commit SHA for reproducible published runs; otherwise the dataset revision is unpinned. The script creates stratified train/validation/test partitions with an 80/10/10 target ratio. The character vocabulary is fitted on training text only; unseen validation/test characters map to UNK. The test partition is used for final metrics after model selection on validation macro-F1.

## Run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --epochs 20 --patience 4 --seed 42 --dataset-revision YOUR_HUGGING_FACE_COMMIT_SHA
```

Use --cpu to force CPU execution. Training uses CUDA when available.

Outputs in artifacts/:
- character_cnn.pt: weights, vocabulary, class mapping, and maximum sequence length
- metrics.json: split sizes, epoch history, validation selection metric, and held-out test metrics
- test_predictions.csv: held-out text, true/predicted labels, softmax confidence and correctness
- confusion_matrix.csv: class-level confusion counts

## Tests

```bash
pip install -r requirements.txt
pip install pytest
pytest -q
```

## Inference

After training, pass a text string and the saved checkpoint to the inference CLI:

```bash
python src/predict.py --model artifacts/character_cnn.pt --text "This is a short English sentence." --top-k 3
```

Use `--cpu` to force CPU inference. The script returns the top-k labels with softmax scores. These scores are not calibrated confidence estimates, and a prediction should not be treated as reliable when the input is outside the training distribution. The inference utility is covered by offline tests, including checkpoint save/load.

## Required analysis before claiming results

1. Compare the CNN against classical baselines using the same dataset revision and seed. Both projects now use the same deterministic two-stage stratified 80/10/10 split algorithm and save row indices in `split_indices.json`. Verify those manifests match before comparing scores. The classical baselines do not use validation for tuning; the CNN uses validation macro-F1 for early stopping.
2. Report accuracy, macro-F1, weighted-F1, class-level precision/recall, and common confusions.
3. Run at least three seeds and report mean and standard deviation; one run is not evidence of robustness.
4. Inspect short-text and code-switching failure cases.
5. Record package versions, hardware, runtime, dataset revision, and exact command.

## Limitations

- Character CNNs learn local patterns but may struggle with extremely short text, transliteration, code-switching, and languages with overlapping scripts.
- A single dataset and random split do not establish real-world generalization.
- No pretrained language model or external linguistic knowledge is used.
- The vocabulary and sequence length are fixed for each run.

Do not invent scores or claim the experiment ran until metrics exist and have been checked.

## Test-set prediction exports

Training writes `test_predictions.csv` with text, true language, predicted language, maximum softmax confidence, and correctness. It also writes `confusion_matrix.csv` with rows as true labels and columns as predicted labels. Treat softmax confidence as an uncalibrated score unless calibration is separately measured.
