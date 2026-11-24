from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "analysis" / "stage_b"
RUN_NAMES = {
    42: "B1-official-frozen-seed42",
    43: "B2-official-frozen-seed43",
    44: "B3-official-frozen-seed44",
}
SPLITS = ("train", "val", "test")
CHECKPOINT_FILES = {
    "final": "metrics.json",
    "best_validation_loss": "metrics_best_val_loss.json",
}


def specificity(matrix: list[list[int]]) -> float:
    normal_as_defect, normal_as_normal = matrix[1]
    return normal_as_normal / max(normal_as_defect + normal_as_normal, 1)


def flatten(seed: int, checkpoint: str, split: str, metrics: dict) -> dict:
    return {
        "seed": seed,
        "checkpoint": checkpoint,
        "split": split,
        "accuracy": metrics["accuracy"],
        "precision_defect": metrics["defect_precision"],
        "recall_defect": metrics["defect_recall"],
        "specificity": specificity(metrics["confusion_matrix_rows_true_cols_pred"]),
        "f1_defect": metrics["defect_f1"],
        "roc_auc_defect": metrics["auc_roc_defect"],
        "loss": metrics["loss"],
        "confusion_matrix_true_0_1_pred_0_1": json.dumps(metrics["confusion_matrix_rows_true_cols_pred"], separators=(",", ":")),
    }


def read_durations() -> dict[str, float]:
    starts, durations = {}, {}
    pattern = re.compile(r"^(\S+) (START|COMPLETE): (B[123]-\S+)")
    for line in (RUNS / "B_STAGE_PIPELINE.log").read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        stamp = datetime.fromisoformat(match.group(1))
        event, name = match.group(2), match.group(3)
        if event == "START":
            starts[name] = stamp
        elif name in starts:
            durations[name] = (stamp - starts[name]).total_seconds()
    return durations


def plot_curves(histories: dict, metric: str, val_metric: str, ylabel: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    for axis, (seed, history) in zip(axes, histories.items()):
        epochs = np.asarray(history["epoch"]) + 1
        axis.plot(epochs, history[metric], label="Train", linewidth=1.8)
        axis.plot(epochs, history[val_metric], label="Validation", linewidth=1.8)
        axis.set_title(f"Seed {seed}")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Study One Stage B: {ylabel}")
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(matrices: dict, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for axis, (seed, matrix) in zip(axes, matrices.items()):
        array = np.asarray(matrix)
        axis.imshow(array, cmap="Blues", vmin=0, vmax=max(1, array.max()))
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(array[row, column]), ha="center", va="center", fontsize=12)
        axis.set_xticks([0, 1], ["Defect", "Normal"])
        axis.set_yticks([0, 1], ["Defect", "Normal"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(f"Seed {seed}")
    fig.suptitle("Stage B test confusion matrices: best validation loss")
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}
    best_test_matrices = {}
    best_epochs = {}
    durations = read_durations()
    duration_rows = []

    for seed, run_name in RUN_NAMES.items():
        run_dir = RUNS / run_name
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        histories[seed] = history
        best_epochs[seed] = int(np.argmin(history["val_loss"])) + 1
        for checkpoint, filename in CHECKPOINT_FILES.items():
            metrics = json.loads((run_dir / filename).read_text(encoding="utf-8"))
            for split in SPLITS:
                rows.append(flatten(seed, checkpoint, split, metrics[split]))
            if checkpoint == "best_validation_loss":
                best_test_matrices[seed] = metrics["test"]["confusion_matrix_rows_true_cols_pred"]
        duration_rows.append({
            "seed": seed,
            "run": run_name,
            "wall_seconds": durations[run_name],
            "wall_minutes": durations[run_name] / 60,
            "best_validation_loss_epoch": best_epochs[seed],
        })

    with (OUTPUT / "stage_b_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    numeric_metrics = ("accuracy", "precision_defect", "recall_defect", "specificity", "f1_defect", "roc_auc_defect", "loss")
    summary_rows = []
    for checkpoint in CHECKPOINT_FILES:
        for split in SPLITS:
            selected = [row for row in rows if row["checkpoint"] == checkpoint and row["split"] == split]
            summary = {"checkpoint": checkpoint, "split": split, "n_seeds": len(selected)}
            for metric in numeric_metrics:
                values = np.asarray([float(row[metric]) for row in selected])
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_sample_sd"] = float(values.std(ddof=1))
            summary_rows.append(summary)
    with (OUTPUT / "stage_b_mean_sd.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (OUTPUT / "stage_b_training_time.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(duration_rows[0]))
        writer.writeheader()
        writer.writerows(duration_rows)

    a1 = json.loads((RUNS / "A1-adam-seed42" / "metrics_best_val_loss.json").read_text(encoding="utf-8"))
    b1 = json.loads((RUNS / RUN_NAMES[42] / "metrics_best_val_loss.json").read_text(encoding="utf-8"))
    comparison = []
    for split in SPLITS:
        comparison.append({
            "split": split,
            "a1_divide_255_accuracy": a1[split]["accuracy"],
            "b1_official_preprocess_accuracy": b1[split]["accuracy"],
            "descriptive_accuracy_difference": b1[split]["accuracy"] - a1[split]["accuracy"],
            "a1_divide_255_loss": a1[split]["loss"],
            "b1_official_preprocess_loss": b1[split]["loss"],
        })
    with (OUTPUT / "seed42_a1_vs_b1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    plot_curves(histories, "accuracy", "val_accuracy", "Accuracy", "accuracy_curves.png")
    plot_curves(histories, "loss", "val_loss", "Loss", "loss_curves.png")
    plot_confusions(best_test_matrices, "confusion_matrices_best_validation.png")

    best_test = next(row for row in summary_rows if row["checkpoint"] == "best_validation_loss" and row["split"] == "test")
    final_test = next(row for row in summary_rows if row["checkpoint"] == "final" and row["split"] == "test")
    total_seconds = sum(row["wall_seconds"] for row in duration_rows)
    lines = [
        "# Stage B result audit",
        "",
        "Frozen ImageNet ResNet50 with official Keras ResNet50 preprocessing, fixed 189/27/55 manifest, Adam 0.001, batch size 30 and 50 epochs.",
        "",
        "## Multi-seed test result",
        "",
        f"- Best-validation accuracy: {best_test['accuracy_mean']:.6f} mean, {best_test['accuracy_sample_sd']:.6f} sample SD.",
        f"- Final accuracy: {final_test['accuracy_mean']:.6f} mean, {final_test['accuracy_sample_sd']:.6f} sample SD.",
        "",
        "## Best validation-loss epochs",
        "",
    ]
    for seed in RUN_NAMES:
        lines.append(f"- Seed {seed}: epoch {best_epochs[seed]}.")
    lines.extend(["", "## Wall-clock duration", ""])
    for row in duration_rows:
        lines.append(f"- Seed {row['seed']}: {row['wall_seconds']:.0f} seconds ({row['wall_minutes']:.2f} minutes).")
    lines.extend(["", f"Total sequential duration: {total_seconds:.0f} seconds ({total_seconds / 60:.2f} minutes)."])
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"stage_b_summary=OK output={OUTPUT}")


if __name__ == "__main__":
    main()

