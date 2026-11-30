"""Evaluate a trained model on the Oxford-IIIT Pet test split."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import get_model
from src.transforms import get_eval_transform
from src.utils import save_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse evaluation configuration."""
    parser = argparse.ArgumentParser(description="Evaluate a Pet classifier on the test split.")
    parser.add_argument("--run", required=True, help="Checkpoint run name, without .pth")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run test evaluation and write metrics, per-class results, and figures."""
    args = parse_args(argv)
    checkpoint_path = Path("checkpoints") / f"{args.run}.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    class_names = checkpoint["class_names"]
    model_name = checkpoint["model_name"]
    strategy = checkpoint["strategy"]
    state_dict = checkpoint["state_dict"]
    if (
        not isinstance(class_names, list)
        or len(class_names) != 37
        or not all(isinstance(class_name, str) for class_name in class_names)
    ):
        raise ValueError("Checkpoint must contain 37 class names.")

    model = get_model(
        name=model_name,
        strategy=strategy,
        num_classes=len(class_names),
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    test_dataset = OxfordIIITPet(
        root="data",
        split="test",
        target_types="category",
        transform=get_eval_transform(),
        download=True,
    )
    if test_dataset.classes != class_names:
        raise ValueError("Checkpoint class_names do not match the test dataset class order.")
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.inference_mode():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            y_true.extend(labels.tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    label_indices = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "test_acc": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }
    per_class = pd.DataFrame(
        [
            {
                "class_name": class_name,
                "precision": report[class_name]["precision"],
                "recall": report[class_name]["recall"],
                "f1": report[class_name]["f1-score"],
                "support": report[class_name]["support"],
            }
            for class_name in class_names
        ],
        columns=["class_name", "precision", "recall", "f1", "support"],
    )

    raw_confusion = confusion_matrix(y_true, y_pred, labels=label_indices)
    normalized_confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=label_indices,
        normalize="true",
    )
    confused_pairs = sorted(
        (
            (true_index, pred_index, int(raw_confusion[true_index, pred_index]))
            for true_index in label_indices
            for pred_index in label_indices
            if true_index != pred_index and raw_confusion[true_index, pred_index] > 0
        ),
        key=lambda pair: (-pair[2], pair[0], pair[1]),
    )[:10]
    top_confused = pd.DataFrame(
        [
            {
                "true_class": class_names[true_index],
                "predicted_class": class_names[pred_index],
                "count": count,
            }
            for true_index, pred_index, count in confused_pairs
        ],
        columns=["true_class", "predicted_class", "count"],
    )

    metrics_path = Path("results") / f"{args.run}_metrics.json"
    per_class_path = Path("results") / "per_class" / f"{args.run}_per_class.csv"
    top_confused_path = Path("results") / "per_class" / f"{args.run}_top_confused.csv"
    confusion_path = Path("results") / "figures" / f"{args.run}_confusion_matrix.png"
    for output_path in (metrics_path, per_class_path, top_confused_path, confusion_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    save_json(metrics, metrics_path)
    per_class.to_csv(per_class_path, index=False)
    top_confused.to_csv(top_confused_path, index=False)

    figure, axis = plt.subplots(figsize=(18, 16))
    image = axis.imshow(normalized_confusion, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, label="Proportion of true class")
    ticks = range(len(class_names))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(class_names, rotation=90, fontsize=7)
    axis.set_yticklabels(class_names, fontsize=7)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(f"Row-normalized confusion matrix: {args.run}")
    figure.tight_layout()
    figure.savefig(confusion_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(
        f"Test accuracy: {metrics['test_acc']:.4f}; "
        f"macro F1: {metrics['macro_f1']:.4f}; "
        f"weighted F1: {metrics['weighted_f1']:.4f}"
    )
    print(f"Saved evaluation outputs for {args.run} under results/.")


if __name__ == "__main__":
    main()
