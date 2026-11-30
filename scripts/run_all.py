"""Run configured training and evaluation experiments."""

import argparse
import itertools
import logging
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("resnet18", "efficientnet_b0")
STRATEGIES = ("freeze", "partial", "full")
AUGMENTATIONS = ("basic", "strong")
LITE_COMBINATIONS = (
    ("freeze", "basic"),
    ("partial", "basic"),
    ("full", "basic"),
    ("full", "strong"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse experiment matrix and run options."""
    parser = argparse.ArgumentParser(description="Run transfer-learning experiments.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--augs", nargs="+", choices=AUGMENTATIONS, default=list(AUGMENTATIONS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--preset", choices=("full", "lite"), default="full")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def build_experiments(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    """Build selected model, strategy, and augmentation combinations."""
    if args.preset == "lite":
        combinations = [
            (strategy, aug)
            for strategy, aug in LITE_COMBINATIONS
            if strategy in args.strategies and aug in args.augs
        ]
    else:
        combinations = list(itertools.product(args.strategies, args.augs))

    return [
        (model, strategy, aug)
        for model in args.models
        for strategy, aug in combinations
    ]


def build_run_names(args: argparse.Namespace) -> list[str]:
    """Build run names in deterministic matrix order."""
    return ["_".join(experiment) for experiment in build_experiments(args)]


def create_logger() -> logging.Logger:
    """Create an append-only log file for run outcomes."""
    log_path = ROOT / "results" / "logs" / "run_all.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("run_all")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def run_command(
    command: list[str],
    run_name: str,
    stage: str,
    logger: logging.Logger,
) -> bool:
    """Run one command, showing its output and recording failures."""
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        logger.error("%s failed for %s: %s", stage, run_name, error)
        print(f"{run_name}: {stage} failed to start: {error}", file=sys.stderr)
        return False

    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")

    if result.returncode != 0:
        logger.error(
            "%s failed for %s (exit %d)\nstdout:\n%s\nstderr:\n%s",
            stage,
            run_name,
            result.returncode,
            result.stdout,
            result.stderr,
        )
        print(f"{run_name}: {stage} failed with exit code {result.returncode}.", file=sys.stderr)
        return False

    logger.info("%s succeeded for %s", stage, run_name)
    return True


def print_run_summary(
    successful_runs: list[str],
    failed_runs: list[str],
    skipped_runs: list[str],
) -> None:
    """Print successful, failed, and skipped experiment names."""
    for label, run_names in (
        ("Successful runs", successful_runs),
        ("Failed runs", failed_runs),
        ("Skipped runs", skipped_runs),
    ):
        print(f"{label} ({len(run_names)}):")
        if run_names:
            for run_name in run_names:
                print(f"  {run_name}")
        else:
            print("  (none)")


def main(argv: list[str] | None = None) -> int:
    """Run training followed by evaluation for each selected experiment."""
    args = parse_args(argv)
    experiments = build_experiments(args)
    run_names = ["_".join(experiment) for experiment in experiments]

    if args.dry_run:
        print(f"Planned runs ({len(run_names)}):")
        for run_name in run_names:
            print(run_name)
        return 0

    logger = create_logger()
    successful_runs: list[str] = []
    failed_runs: list[str] = []
    skipped_runs: list[str] = []
    train_script = ROOT / "src" / "train.py"
    evaluate_script = ROOT / "src" / "evaluate.py"

    for model, strategy, aug in experiments:
        run_name = f"{model}_{strategy}_{aug}"
        checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pth"
        if checkpoint_path.exists() and not args.force:
            logger.info("Skipped %s because its checkpoint already exists", run_name)
            print(f"Skipping {run_name}: checkpoint already exists.")
            skipped_runs.append(run_name)
            continue

        train_command = [
            sys.executable,
            str(train_script),
            "--model",
            model,
            "--strategy",
            strategy,
            "--aug",
            aug,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--num_workers",
            str(args.num_workers),
            "--amp",
        ]
        if not run_command(train_command, run_name, "training", logger):
            failed_runs.append(run_name)
            continue

        if not checkpoint_path.is_file():
            logger.error("Training completed for %s but did not create %s", run_name, checkpoint_path)
            print(f"{run_name}: training did not create the expected checkpoint.", file=sys.stderr)
            failed_runs.append(run_name)
            continue

        evaluate_command = [sys.executable, str(evaluate_script), "--run", run_name]
        if run_command(evaluate_command, run_name, "evaluation", logger):
            successful_runs.append(run_name)
        else:
            failed_runs.append(run_name)

    print_run_summary(successful_runs, failed_runs, skipped_runs)
    logger.info(
        "Run summary: %d successful, %d failed, %d skipped",
        len(successful_runs),
        len(failed_runs),
        len(skipped_runs),
    )
    return 1 if failed_runs else 0


if __name__ == "__main__":
    raise SystemExit(main())
