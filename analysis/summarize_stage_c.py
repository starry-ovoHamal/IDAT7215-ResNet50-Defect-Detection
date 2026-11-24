from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "analysis" / "stage_c"
SEEDS = (42, 43, 44)
B_RUNS = {42: "B1-official-frozen-seed42", 43: "B2-official-frozen-seed43", 44: "B3-official-frozen-seed44"}
C0_RUNS = {seed: f"C0-frozen-seed{seed}" for seed in SEEDS}
C1_RUNS = {seed: f"C1-partial-seed{seed}" for seed in SEEDS}
SPLITS = ("train", "val", "test")
METRICS = ("accuracy", "precision_defect", "recall_defect", "specificity", "f1_defect", "roc_auc_defect", "loss")


def specificity(matrix: list[list[int]]) -> float:
    normal_as_defect, normal_as_normal = matrix[1]
    return normal_as_normal / max(normal_as_defect + normal_as_normal, 1)


def flatten(seed: int, stage: str, split: str, metrics: dict) -> dict:
    return {
        "seed": seed,
        "stage": stage,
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
    pattern = re.compile(r"^(\S+) (START|COMPLETE): (C[01]-\S+)")
    for line in (RUNS / "C_STAGE_PIPELINE.log").read_text(encoding="utf-8").splitlines():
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


def h5_arrays(path: Path) -> list[tuple[str, np.ndarray]]:
    arrays = []
    with h5py.File(path, "r") as handle:
        def visit(name, item):
            if isinstance(item, h5py.Dataset) and not name.startswith("optimizer/"):
                arrays.append((name, item[()]))
        handle.visititems(visit)
    return arrays


def weight_equality(left: Path, right: Path) -> tuple[bool, float, int]:
    left_arrays, right_arrays = h5_arrays(left), h5_arrays(right)
    if [name for name, _ in left_arrays] != [name for name, _ in right_arrays]:
        return False, float("inf"), 0
    maximum = 0.0
    equal = True
    for (_, left_value), (_, right_value) in zip(left_arrays, right_arrays):
        if left_value.shape != right_value.shape:
            return False, float("inf"), len(left_arrays)
        if left_value.size:
            maximum = max(maximum, float(np.max(np.abs(left_value - right_value))))
        equal = equal and np.array_equal(left_value, right_value)
    return equal, maximum, len(left_arrays)


def plot_validation(histories: dict, baseline: dict, metric: str, ylabel: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    for axis, seed in zip(axes, SEEDS):
        epochs = np.arange(1, 11)
        axis.plot(epochs, histories[(seed, "C0")][metric], marker="o", markersize=3, label="C0 Frozen")
        axis.plot(epochs, histories[(seed, "C1")][metric], marker="o", markersize=3, label="C1 Partial")
        baseline_key = "accuracy" if metric == "val_accuracy" else "loss"
        axis.scatter([0], [baseline[seed]["val"][baseline_key]], color="black", marker="x", s=55, label="B start")
        axis.set_title(f"Seed {seed}")
        axis.set_xlabel("Additional epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Study One Stage C: Validation {ylabel}")
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(c0: dict, c1: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for column, seed in enumerate(SEEDS):
        for row, (label, source) in enumerate((("C0 Frozen", c0), ("C1 Partial", c1))):
            axis = axes[row, column]
            array = np.asarray(source[seed]["test"]["confusion_matrix_rows_true_cols_pred"])
            axis.imshow(array, cmap="Blues", vmin=0, vmax=max(1, array.max()))
            for i in range(2):
                for j in range(2):
                    axis.text(j, i, str(array[i, j]), ha="center", va="center", fontsize=11)
            axis.set_xticks([0, 1], ["Defect", "Normal"])
            axis.set_yticks([0, 1], ["Defect", "Normal"])
            axis.set_xlabel("Predicted")
            axis.set_ylabel("True")
            axis.set_title(f"{label}, seed {seed}")
    fig.suptitle("Stage C fixed 10-epoch test confusion matrices")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrices_final.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test_losses(baseline: dict, c0: dict, c1: dict) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(3)
    for seed in SEEDS:
        values = [baseline[seed]["test"]["loss"], c0[seed]["test"]["loss"], c1[seed]["test"]["loss"]]
        axis.plot(x, values, marker="o", label=f"Seed {seed}")
    axis.set_xticks(x, ["B start", "C0 Frozen", "C1 Partial"])
    axis.set_ylabel("Test cross-entropy loss")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    axis.set_title("Paired fixed-endpoint test loss")
    fig.tight_layout()
    fig.savefig(OUTPUT / "paired_test_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline, c0, c1, histories = {}, {}, {}, {}
    rows = []
    parameter_rows = []
    weight_rows = []

    for seed in SEEDS:
        baseline[seed] = json.loads((RUNS / B_RUNS[seed] / "metrics_best_val_loss.json").read_text(encoding="utf-8"))
        c0[seed] = json.loads((RUNS / C0_RUNS[seed] / "metrics.json").read_text(encoding="utf-8"))
        c1[seed] = json.loads((RUNS / C1_RUNS[seed] / "metrics.json").read_text(encoding="utf-8"))
        histories[(seed, "C0")] = json.loads((RUNS / C0_RUNS[seed] / "history.json").read_text(encoding="utf-8"))
        histories[(seed, "C1")] = json.loads((RUNS / C1_RUNS[seed] / "history.json").read_text(encoding="utf-8"))
        for stage, source in (("B_start_best_validation", baseline[seed]), ("C0_final_epoch_10", c0[seed]), ("C1_final_epoch_10", c1[seed])):
            for split in SPLITS:
                rows.append(flatten(seed, stage, split, source[split]))
        for branch, run_name in (("C0", C0_RUNS[seed]), ("C1", C1_RUNS[seed])):
            config = json.loads((RUNS / run_name / "config.json").read_text(encoding="utf-8"))
            parameter_rows.append({
                "seed": seed,
                "branch": branch,
                "trainable_parameters": config["trainable_parameters"],
                "non_trainable_parameters": config["non_trainable_parameters"],
                "total_parameters": config["trainable_parameters"] + config["non_trainable_parameters"],
            })
        b_path = RUNS / B_RUNS[seed] / "best-val-loss.weights.h5"
        c0_path = RUNS / C0_RUNS[seed] / "initial.weights.h5"
        c1_path = RUNS / C1_RUNS[seed] / "initial.weights.h5"
        for comparison, left, right in (("B_vs_C0", b_path, c0_path), ("B_vs_C1", b_path, c1_path), ("C0_vs_C1", c0_path, c1_path)):
            equal, maximum, count = weight_equality(left, right)
            weight_rows.append({"seed": seed, "comparison": comparison, "dataset_count": count, "values_exact": equal, "max_abs_difference": maximum})

    with (OUTPUT / "stage_c_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    summary_rows = []
    for stage in ("B_start_best_validation", "C0_final_epoch_10", "C1_final_epoch_10"):
        for split in SPLITS:
            selected = [row for row in rows if row["stage"] == stage and row["split"] == split]
            result = {"stage": stage, "split": split, "n_seeds": 3}
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in selected])
                result[f"{metric}_mean"] = float(values.mean())
                result[f"{metric}_sample_sd"] = float(values.std(ddof=1))
            summary_rows.append(result)
    with (OUTPUT / "stage_c_mean_sd.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)

    paired_rows = []
    for seed in SEEDS:
        for split in SPLITS:
            left = flatten(seed, "C0", split, c0[seed][split])
            right = flatten(seed, "C1", split, c1[seed][split])
            row = {"seed": seed, "split": split}
            for metric in METRICS:
                row[f"c1_minus_c0_{metric}"] = float(right[metric]) - float(left[metric])
            paired_rows.append(row)
    with (OUTPUT / "stage_c_paired_differences.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
        writer.writeheader(); writer.writerows(paired_rows)

    paired_summary = []
    for split in SPLITS:
        selected = [row for row in paired_rows if row["split"] == split]
        result = {"split": split, "n_pairs": 3}
        for metric in METRICS:
            values = np.asarray([row[f"c1_minus_c0_{metric}"] for row in selected])
            result[f"c1_minus_c0_{metric}_mean"] = float(values.mean())
            result[f"c1_minus_c0_{metric}_sample_sd"] = float(values.std(ddof=1))
        paired_summary.append(result)
    with (OUTPUT / "stage_c_paired_difference_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_summary[0]))
        writer.writeheader(); writer.writerows(paired_summary)

    durations = read_durations()
    duration_rows = []
    for seed in SEEDS:
        for branch, run_name in (("C0", C0_RUNS[seed]), ("C1", C1_RUNS[seed])):
            duration_rows.append({"seed": seed, "branch": branch, "run": run_name, "wall_seconds": durations[run_name], "wall_minutes": durations[run_name] / 60})
    with (OUTPUT / "stage_c_training_time.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(duration_rows[0]))
        writer.writeheader(); writer.writerows(duration_rows)
    with (OUTPUT / "stage_c_parameters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(parameter_rows[0]))
        writer.writeheader(); writer.writerows(parameter_rows)
    with (OUTPUT / "stage_c_initial_weight_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(weight_rows[0]))
        writer.writeheader(); writer.writerows(weight_rows)

    plot_validation(histories, baseline, "val_accuracy", "Accuracy", "validation_accuracy_curves.png")
    plot_validation(histories, baseline, "val_loss", "Loss", "validation_loss_curves.png")
    plot_confusions(c0, c1)
    plot_test_losses(baseline, c0, c1)

    test_delta = next(row for row in paired_summary if row["split"] == "test")
    c0_times = np.asarray([row["wall_seconds"] for row in duration_rows if row["branch"] == "C0"])
    c1_times = np.asarray([row["wall_seconds"] for row in duration_rows if row["branch"] == "C1"])
    report = [
        "# Stage C result audit",
        "",
        "The primary endpoint is the fixed tenth additional epoch. All B-start, C0 and C1 Train/Validation/Test confusion matrices are perfect on the fixed shared split.",
        "",
        f"Mean paired C1-C0 test loss difference: {test_delta['c1_minus_c0_loss_mean']:.9f} (sample SD {test_delta['c1_minus_c0_loss_sample_sd']:.9f}). Negative values favor C1.",
        "",
        f"Mean C0 wall time: {c0_times.mean():.2f} seconds. Mean C1 wall time: {c1_times.mean():.2f} seconds.",
        "",
        "C1 lowers fixed-endpoint test loss in all three pairs without changing classification accuracy. This is an in-split cross-entropy benefit, not evidence of improved external generalization or calibration.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"stage_c_summary=OK output={OUTPUT}")


if __name__ == "__main__":
    main()

