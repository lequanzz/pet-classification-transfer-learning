"""Combine evaluation metrics and training histories into a comparison table."""

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (
    "run",
    "model",
    "strategy",
    "aug",
    "test_acc",
    "macro_f1",
    "train_time_s",
    "trainable_params",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as input_file:
        value = json.load(input_file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return value


def _as_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    return float(value)


def collect_results(results_dir: Path = ROOT / "results") -> list[dict[str, Any]]:
    """Collect complete metrics/history pairs and write comparison.csv."""
    history_dir = results_dir / "history"
    metrics_paths = {
        path.name.removesuffix("_metrics.json"): path
        for path in results_dir.glob("*_metrics.json")
    }
    history_paths = {
        path.name.removesuffix("_history.json"): path
        for path in history_dir.glob("*_history.json")
    }

    rows: list[dict[str, Any]] = []
    for run_name in sorted(metrics_paths.keys() | history_paths.keys()):
        metrics_path = metrics_paths.get(run_name)
        history_path = history_paths.get(run_name)
        if metrics_path is None:
            print(f"Warning: missing {results_dir / f'{run_name}_metrics.json'}; skipping {run_name}.")
            continue
        if history_path is None:
            print(f"Warning: missing {history_dir / f'{run_name}_history.json'}; skipping {run_name}.")
            continue

        try:
            model, strategy, aug = run_name.rsplit("_", maxsplit=2)
            metrics = _read_json(metrics_path)
            history = _read_json(history_path)
            epoch_times = history["epoch_time_s"]
            trainable_params = history["trainable_params"]
            if not isinstance(epoch_times, list):
                raise ValueError("history epoch_time_s must be a list.")
            if isinstance(trainable_params, bool) or not isinstance(trainable_params, int):
                raise ValueError("history trainable_params must be an integer.")

            rows.append(
                {
                    "run": run_name,
                    "model": model,
                    "strategy": strategy,
                    "aug": aug,
                    "test_acc": _as_number(metrics["test_acc"], "test_acc"),
                    "macro_f1": _as_number(metrics["macro_f1"], "macro_f1"),
                    "train_time_s": math.fsum(
                        _as_number(epoch_time, "epoch_time_s") for epoch_time in epoch_times
                    ),
                    "trainable_params": trainable_params,
                }
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            print(f"Warning: invalid results for {run_name}: {error}; skipping.")

    comparison_path = results_dir / "comparison.csv"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with comparison_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} runs to {comparison_path}.")
    return rows


if __name__ == "__main__":
    collect_results()
