"""Run matched-seed classical and neural language-ID experiments.

Run from any directory:
    python projects/run_language_id_comparison.py --seeds 42 43 44

The script intentionally verifies identical row-index manifests before
summarizing any cross-model comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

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
    records: dict[str, dict[str, list[float]]] = {}
    for seed in args.seeds:
        classical_out = output_root / f"seed-{seed}" / "classical"
        neural_out = output_root / f"seed-{seed}" / "neural"
        common = ["--dataset", args.dataset]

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
        for model_name, metrics in classical_metrics.items():
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                records.setdefault(model_name, {}).setdefault(metric, []).append(
                    float(metrics[metric])
                )
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            records.setdefault("character_cnn", {}).setdefault(metric, []).append(
                float(neural_metrics[metric])
            )
        print(f"Verified matching train/validation/test row indices for seed {seed}.")

    summary = {
        model: {
            metric: {
                "mean": mean(values),
                "population_std": pstdev(values),
                "runs": values,
            }
            for metric, values in metrics.items()
        }
        for model, metrics in records.items()
    }
    output_root.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": args.dataset,
        "seeds": args.seeds,
        "note": "Cross-model comparison is valid only because row-index split manifests matched for every seed.",
        "summary": summary,
    }
    with (output_root / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {output_root / 'comparison_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="papluca/language-identification")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", default="artifacts/language-id-comparison")
    options = parser.parse_args()
    if len(set(options.seeds)) != len(options.seeds):
        parser.error("seeds must be unique")
    if not options.seeds:
        parser.error("provide at least one seed")
    if options.epochs < 1 or options.patience < 1:
        parser.error("epochs and patience must be positive")
    main(options)
