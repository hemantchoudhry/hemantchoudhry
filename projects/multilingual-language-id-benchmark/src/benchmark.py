"""Reproducible classical baseline benchmark for language identification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def load_data(dataset_name: str, dataset_revision: str | None = None) -> tuple[list[str], list[str]]:
    """Load text and labels from a Hugging Face dataset."""
    dataset = load_dataset(dataset_name, revision=dataset_revision)
    split_name = "train" if "train" in dataset else next(iter(dataset.keys()))
    split = dataset[split_name]
    label_features = split.features
    frame = split.to_pandas()

    text_column = "text" if "text" in frame.columns else None
    label_column = next(
        (name for name in ("labels", "label", "language") if name in frame.columns),
        None,
    )
    if text_column is None or label_column is None:
        raise ValueError(
            "Dataset must contain a 'text' column and one of: "
            "'labels', 'label', 'language'. "
            f"Found columns: {list(frame.columns)}"
        )

    frame = frame[[text_column, label_column]].dropna()
    frame[text_column] = frame[text_column].astype(str).str.strip()
    label_feature = label_features[label_column]
    if hasattr(label_feature, "int2str"):
        frame[label_column] = frame[label_column].map(
            lambda value: label_feature.int2str(int(value))
        )
    frame[label_column] = frame[label_column].astype(str)
    frame = frame[frame[text_column].str.len() > 0]

    if frame[label_column].nunique() < 2:
        raise ValueError("At least two distinct language labels are required.")

    return frame[text_column].tolist(), frame[label_column].tolist()


def stratified_split_indices(labels: list[str], seed: int = 42):
    """Return identical 80/10/10 row indices for both project implementations."""
    import numpy as np
    indices = np.arange(len(labels))
    train_idx, remaining_idx = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=labels
    )
    valid_idx, test_idx = train_test_split(
        remaining_idx, test_size=0.5, random_state=seed,
        stratify=[labels[i] for i in remaining_idx]
    )
    return train_idx.tolist(), valid_idx.tolist(), test_idx.tolist()


def build_models(random_state: int) -> dict[str, Pipeline]:
    """Create comparable pipelines; vectorizers are fitted on training data only."""
    vectorizer = {
        "analyzer": "char",
        "ngram_range": (2, 5),
        "min_df": 2,
        "sublinear_tf": True,
        "max_features": 300_000,
    }
    return {
        "naive_bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer)),
                ("classifier", MultinomialNB(alpha=0.1)),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def run(args: argparse.Namespace) -> None:
    texts, labels = load_data(args.dataset, args.dataset_revision)
    texts = [" ".join(str(text).lower().split()) for text in texts]
    train_idx, valid_idx, test_idx = stratified_split_indices(labels, args.random_state)
    x_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    x_test = [texts[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "dataset": args.dataset,
        "dataset_revision": args.dataset_revision,
        "dataset_rows_after_cleaning": len(texts),
        "source_split": "train",
        "official_validation_and_test_splits_used": False,
        "train_rows": len(x_train),
        "validation_rows": len(valid_idx),
        "test_rows": len(x_test),
        "random_state": args.random_state,
        "split": "stratified 80/10/10; shared two-stage sklearn split",
        "feature_extraction": "character TF-IDF, n-grams 2-5",
        "models": {},
    }

    with (output_dir / "split_indices.json").open("w", encoding="utf-8") as file:
        json.dump({"seed": args.random_state, "train": train_idx,
                   "validation": valid_idx, "test": test_idx}, file, indent=2)

    for name, model in build_models(args.random_state).items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)
        confidence = probabilities.max(axis=1)
        labels_sorted = sorted(set(y_test) | set(predictions))
        pd.DataFrame({
            "text": x_test,
            "true_label": y_test,
            "predicted_label": predictions,
            "confidence": confidence,
            "correct": [actual == predicted for actual, predicted in zip(y_test, predictions)],
        }).to_csv(output_dir / f"{name}_test_predictions.csv", index=False)

        results["models"][name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
            "classification_report": classification_report(
                y_test, predictions, output_dict=True, zero_division=0
            ),
        }

        matrix = confusion_matrix(y_test, predictions, labels=labels_sorted)
        pd.DataFrame(
            matrix, index=labels_sorted, columns=labels_sorted
        ).to_csv(output_dir / f"{name}_confusion_matrix.csv")

        joblib.dump(model, output_dir / f"{name}.joblib")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print(json.dumps(
        {
            name: {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            }
            for name, metrics in results["models"].items()
        },
        indent=2,
    ))
    print(f"Full metrics and artifacts saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="papluca/language-identification",
        help="Hugging Face dataset identifier.",
    )
    parser.add_argument("--dataset-revision", default=None, help="Optional immutable Hugging Face dataset commit revision.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    run(parse_args())
