"""Run matched-seed classical and neural language-ID experiments.

Run from any directory:
    python projects/run_language_id_comparison.py --seeds 42 43 44

The script intentionally verifies identical row-index manifests before
summarizing any cross-model comparison.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
from importlib.metadata import PackageNotFoundError, version
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL = ROOT / "projects/multilingual-language-id-benchmark"
NEURAL = ROOT / "projects/neural-language-identification"


def run_command(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main(args: argparse.Namespace) -> None:
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, list[float]]] = {}
    expected_models = None
    run_records = []
    for seed in args.seeds:
        classical_out = output_root / f"seed-{seed}" / "classical"
        neural_out = output_root / f"seed-{seed}" / "neural"
        common = ["--dataset", args.dataset]
        if args.dataset_revision:
            common.extend(["--dataset-revision", args.dataset_revision])

        run_command(
            [sys.executable, "src/benchmark.py", *common,
             "--random-state", str(seed), "--output-dir", str(classical_out)],
            CLASSICAL,
        )
        neural_command = [
            sys.executable, "src/train.py", *common, "--seed", str(seed),
            "--output-dir", str(neural_out), "--epochs", str(args.epochs),
            "--patience", str(args.patience),
        ]
        if args.cpu:
            neural_command.append("--cpu")
        run_command(neural_command, NEURAL)

        classical_split = read_json(classical_out / "split_indices.json")
        neural_split = read_json(neural_out / "split_indices.json")
        if classical_split != neural_split:
            raise RuntimeError(
                f"Split mismatch for seed {seed}; refusing invalid model comparison."
            )

        classical_metrics = read_json(classical_out / "metrics.json")["models"]
        neural_metrics = read_json(neural_out / "metrics.json")["test"]
        model_names = set(classical_metrics) | {"character_cnn"}
        if expected_models is None:
            expected_models = model_names
        elif model_names != expected_models:
            raise RuntimeError(f"Model set changed for seed {seed}: {sorted(model_names)}")
        for model_name, metrics in classical_metrics.items():
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                records.setdefault(model_name, {}).setdefault(metric, []).append(
                    float(metrics[metric])
                )
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            records.setdefault("character_cnn", {}).setdefault(metric, []).append(
                float(neural_metrics[metric])
            )
        run_records.append({"seed": seed, "split_manifest": classical_split})
        print(f"Verified matching train/validation/test row indices for seed {seed}.")

    run_command(
        [sys.executable, "src/error_analysis.py", "--results-dir", str(output_root)],
        CLASSICAL,
    )

    summary = {
        model: {
            metric: {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "runs": values,
            }
            for metric, values in metrics.items()
        }
        for model, metrics in records.items()
    }
    package_versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "datasets", "torch"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"
    result = {
        "dataset": args.dataset,
        "dataset_revision": args.dataset_revision,
        "seeds": args.seeds,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": package_versions,
        "runs": run_records,
        "note": "Cross-model comparison is valid only because row-index split manifests matched for every seed.",
        "summary": summary,
    }
    with (output_root / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    lines = [
        "# Matched-seed language identification comparison", "",
        f"- Dataset: {args.dataset}",
        "- Dataset revision: " + (args.dataset_revision or "UNPINNED"),
        f"- Seeds: {', '.join(map(str, args.seeds))}",
        f"- Python: {platform.python_version()}",
        "- Values are mean ± sample standard deviation across seeds.", "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|",
    ]
    for model_name, metrics in summary.items():
        cells = [
            f"{metrics[metric]['mean']:.4f} ± {metrics[metric]['sample_std']:.4f}"
            for metric in ("accuracy", "macro_f1", "weighted_f1")
        ]
        lines.append(f"| {model_name} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Interpretation limits", "",
        "- Three seeds are a basic stability check, not evidence of statistical significance.",
        "- The CNN uses validation macro-F1 for early stopping; classical baselines use fixed hyperparameters.",
        "- Report dataset revision, license, hardware, and package versions with public claims.",
        "- Inspect per-class metrics and confusion matrices before drawing conclusions.", "",
    ]
    (output_root / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {output_root / 'comparison_summary.json'}")
    print(f"Saved report to {output_root / 'comparison_report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="papluca/language-identification")
    parser.add_argument("--dataset-revision", default=None, help="Immutable Hugging Face dataset commit revision for reproducibility.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", default="artifacts/language-id-comparison")
    options = parser.parse_args()
    if len(set(options.seeds)) != len(options.seeds):
        parser.error("seeds must be unique")
    if len(options.seeds) < 2:
        parser.error("provide at least two seeds for a multi-seed comparison")
    if options.epochs < 1 or options.patience < 1:
        parser.error("epochs and patience must be positive")
    main(options)
