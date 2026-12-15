"""Summarize language-ID test errors by input length and confusion pair."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def length_bucket(length: int) -> str:
    if length <= 20:
        return "1-20"
    if length <= 50:
        return "21-50"
    if length <= 100:
        return "51-100"
    return "101+"


def analyze_predictions(results_dir: Path, top_confusions: int = 10) -> dict:
    files = sorted(results_dir.glob("seed-*/classical/*_test_predictions.csv"))
    files += sorted(results_dir.glob("seed-*/neural/test_predictions.csv"))
    if not files:
        raise FileNotFoundError(
            f"No test prediction CSV files found under {results_dir}. "
            "Run the matched-seed experiment first."
        )

    output = {}
    for path in files:
        seed = path.parts[-3] if path.parent.name in {"classical", "neural"} else "unknown"
        if path.name == "test_predictions.csv":
            model = "character_cnn"
        else:
            model = path.name.removesuffix("_test_predictions.csv")
        buckets = defaultdict(lambda: {"count": 0, "correct": 0})
        confusions = Counter()
        total = correct_total = 0
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"text", "true_label", "predicted_label", "correct"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} is missing columns: {sorted(required)}")
            for row in reader:
                is_correct = row["correct"].strip().lower() == "true"
                bucket = length_bucket(len(row["text"]))
                buckets[bucket]["count"] += 1
                buckets[bucket]["correct"] += int(is_correct)
                total += 1
                correct_total += int(is_correct)
                if not is_correct:
                    confusions[(row["true_label"], row["predicted_label"])] += 1
        if total == 0:
            raise ValueError(f"{path} contains no prediction rows")
        output[f"{seed}/{model}"] = {
            "seed": seed,
            "model": model,
            "rows": total,
            "accuracy": correct_total / total,
            "by_text_length": {
                name: {
                    "rows": values["count"],
                    "accuracy": values["correct"] / values["count"],
                }
                for name, values in buckets.items()
            },
            "top_confusions": [
                {"true_label": pair[0], "predicted_label": pair[1], "count": count}
                for pair, count in confusions.most_common(top_confusions)
            ],
            "source_file": str(path),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("artifacts/language-id-comparison"))
    parser.add_argument("--top-confusions", type=int, default=10)
    args = parser.parse_args()
    if args.top_confusions < 1:
        parser.error("--top-confusions must be positive")
    results = analyze_predictions(args.results_dir, args.top_confusions)
    payload = {
        "method": "Per-seed test-set accuracy grouped by raw character length; confusion pairs count incorrect predictions.",
        "runs": results,
        "warning": "Length slices and confusion counts are descriptive diagnostics, not independent statistical tests.",
    }
    json_path = args.results_dir / "error_analysis.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Language identification error analysis", "",
        "Accuracy by input character length and most frequent misclassifications.", "",
        "| Seed / model | Overall accuracy | Length bucket | Rows | Accuracy |",
        "|---|---:|---|---:|---:|",
    ]
    for run in results.values():
        for bucket, metrics in run["by_text_length"].items():
            lines.append(
                f"| {run['seed']} / {run['model']} | {run['accuracy']:.4f} | "
                f"{bucket} | {metrics['rows']} | {metrics['accuracy']:.4f} |"
            )
    lines += ["", "## Most common confusions", ""]
    for run in results.values():
        lines.append(f"### {run['seed']} / {run['model']}")
        if not run["top_confusions"]:
            lines.append("No misclassifications in this test partition.")
        else:
            for item in run["top_confusions"]:
                lines.append(
                    f"- {item['true_label']} predicted as {item['predicted_label']}: {item['count']}"
                )
        lines.append("")
    lines += [
        "## Caution", "",
        "These are descriptive diagnostics on held-out predictions. Do not treat repeated test examples across seeds as independent observations or infer statistical significance from these tables.",
        "",
    ]
    (args.results_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {json_path} and {args.results_dir / 'error_analysis.md'}")


if __name__ == "__main__":
    main()
