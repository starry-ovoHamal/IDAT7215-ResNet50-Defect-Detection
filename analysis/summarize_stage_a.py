from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "analysis" / "stage_a"
ORIGINAL_ROOT = ROOT.parent / "AM3d" / "Studyone"
RUN_NAMES = {
    "Adam": "A1-adam-seed42",
    "SGD": "A2-sgd-seed42",
    "RMSprop": "A3-rmsprop-seed42",
}
ORIGINAL_FILES = {
    "Adam": ORIGINAL_ROOT / "Adam" / "resnet50model_results.xlsx",
    "SGD": ORIGINAL_ROOT / "Sgd" / "resnet50model_results.xlsx",
    "RMSprop": ORIGINAL_ROOT / "rmsprop" / "resnet50model_results.xlsx",
}
SPLITS = ("train", "val", "test")
DISPLAY_SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}


def specificity(cm: list[list[int]]) -> float:
    normal_as_defect, normal_as_normal = cm[1]
    return normal_as_normal / max(normal_as_defect + normal_as_normal, 1)


def metric_row(source: str, optimizer: str, checkpoint: str, split: str, metrics: dict) -> dict:
    return {
        "source": source,
        "optimizer": optimizer,
        "checkpoint": checkpoint,
        "split": DISPLAY_SPLITS[split],
        "accuracy": metrics["accuracy"],
        "precision_defect": metrics["defect_precision"],
        "recall_defect": metrics["defect_recall"],
        "specificity": specificity(metrics["confusion_matrix_rows_true_cols_pred"]),
        "f1_defect": metrics["defect_f1"],
        "roc_auc_defect": metrics["auc_roc_defect"],
        "loss": metrics["loss"],
        "confusion_matrix_true_0_1_pred_0_1": json.dumps(metrics["confusion_matrix_rows_true_cols_pred"], separators=(",", ":")),
    }


def xlsx_cells(path: Path) -> dict[str, dict[str, str]]:
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ns = {"m": main_ns}
    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.findall(".//m:t", ns)) for item in root.findall("m:si", ns)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relation_map = {item.attrib["Id"]: item.attrib["Target"] for item in relations}
        result = {}
        for sheet in workbook.findall(".//m:sheet", ns):
            relation_id = sheet.attrib[f"{{{rel_ns}}}id"]
            target = relation_map[relation_id]
            target = "xl/" + target.lstrip("/") if not target.startswith("/") else target.lstrip("/")
            root = ET.fromstring(archive.read(target))
            cells = {}
            for cell in root.findall(".//m:c", ns):
                value = cell.find("m:v", ns)
                text = "" if value is None else value.text or ""
                if cell.attrib.get("t") == "s" and text:
                    text = shared[int(text)]
                cells[cell.attrib["r"]] = text
            result[sheet.attrib["name"]] = cells
        return result


def load_original(path: Path) -> dict[str, dict]:
    sheets = xlsx_cells(path)
    metrics = sheets["Metrics"]
    rows = {"train": 2, "val": 3, "test": 4}
    cm_sheets = {"train": "Train Confusion Matrix", "val": "Validation Confusion Matrix", "test": "Test Confusion Matrix"}
    result = {}
    for split, row in rows.items():
        raw_cm = sheets[cm_sheets[split]]
        # Original sheet layout is [[TN, FP], [FN, TP]]. Convert to this
        # project layout: rows true Defect/Normal, columns predicted Defect/Normal.
        tn, fp = int(float(raw_cm["B2"])), int(float(raw_cm["C2"]))
        fn, tp = int(float(raw_cm["B3"])), int(float(raw_cm["C3"]))
        result[split] = {
            "accuracy": float(metrics[f"B{row}"]),
            "defect_precision": float(metrics[f"C{row}"]),
            "defect_recall": float(metrics[f"D{row}"]),
            "defect_f1": float(metrics[f"E{row}"]),
            "auc_roc_defect": float(metrics[f"H{row}"]),
            "loss": None,
            "confusion_matrix_rows_true_cols_pred": [[tp, fn], [fp, tn]],
        }
    return result


def original_row(optimizer: str, split: str, metrics: dict) -> dict:
    return {
        "source": "Original author result artifact (272 images)",
        "optimizer": optimizer,
        "checkpoint": "Reported result; checkpoint rule not published",
        "split": DISPLAY_SPLITS[split],
        "accuracy": metrics["accuracy"],
        "precision_defect": metrics["defect_precision"],
        "recall_defect": metrics["defect_recall"],
        "specificity": specificity(metrics["confusion_matrix_rows_true_cols_pred"]),
        "f1_defect": metrics["defect_f1"],
        "roc_auc_defect": metrics["auc_roc_defect"],
        "loss": "",
        "confusion_matrix_true_0_1_pred_0_1": json.dumps(metrics["confusion_matrix_rows_true_cols_pred"], separators=(",", ":")),
    }


def read_durations() -> dict[str, float]:
    starts = {}
    durations = {}
    pattern = re.compile(r"^(\S+) (START|COMPLETE): (A[123]-\S+)")
    for line in (RUNS / "A_STAGE_PIPELINE.log").read_text(encoding="utf-8").splitlines():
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


def plot_curves(histories: dict, key: str, val_key: str, ylabel: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    for axis, (optimizer, history) in zip(axes, histories.items()):
        epochs = np.asarray(history["epoch"]) + 1
        axis.plot(epochs, history[key], label="Train", linewidth=1.8)
        axis.plot(epochs, history[val_key], label="Validation", linewidth=1.8)
        axis.set_title(optimizer)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Study One Stage A: {ylabel}")
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(matrices: dict, title: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for axis, (optimizer, matrix) in zip(axes, matrices.items()):
        array = np.asarray(matrix)
        axis.imshow(array, cmap="Blues", vmin=0, vmax=max(1, array.max()))
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(array[row, column]), ha="center", va="center", fontsize=12)
        axis.set_xticks([0, 1], ["Defect", "Normal"])
        axis.set_yticks([0, 1], ["Defect", "Normal"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(optimizer)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = {}
    best_test_matrices = {}
    final_test_matrices = {}
    durations = read_durations()
    duration_rows = []

    for optimizer, run_name in RUN_NAMES.items():
        run_dir = RUNS / run_name
        histories[optimizer] = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        final = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        best = json.loads((run_dir / "metrics_best_val_loss.json").read_text(encoding="utf-8"))
        for split in SPLITS:
            rows.append(metric_row("Current public 271-image reproduction", optimizer, "Final epoch", split, final[split]))
            rows.append(metric_row("Current public 271-image reproduction", optimizer, "Best validation loss", split, best[split]))
        best_test_matrices[optimizer] = best["test"]["confusion_matrix_rows_true_cols_pred"]
        final_test_matrices[optimizer] = final["test"]["confusion_matrix_rows_true_cols_pred"]
        duration_rows.append({"optimizer": optimizer, "run": run_name, "wall_seconds": durations[run_name], "wall_minutes": durations[run_name] / 60})

    for optimizer, path in ORIGINAL_FILES.items():
        original = load_original(path)
        for split in SPLITS:
            rows.append(original_row(optimizer, split, original[split]))

    fieldnames = list(rows[0])
    with (OUTPUT / "stage_a_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (OUTPUT / "stage_a_training_time.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(duration_rows[0]))
        writer.writeheader()
        writer.writerows(duration_rows)

    plot_curves(histories, "accuracy", "val_accuracy", "Accuracy", "accuracy_curves.png")
    plot_curves(histories, "loss", "val_loss", "Loss", "loss_curves.png")
    plot_confusions(best_test_matrices, "Stage A test confusion matrices: best validation loss", "confusion_matrices_best_validation.png")
    plot_confusions(final_test_matrices, "Stage A test confusion matrices: final epoch", "confusion_matrices_final.png")

    sgd_best = best_test_matrices["SGD"]
    sgd_final = final_test_matrices["SGD"]
    report = [
        "# Stage A result audit",
        "",
        "The current experiments use the fixed public 271-image 189/27/55 split. The original artifacts reflect 272 images and an unpublished per-image split, so accuracy differences are descriptive and are not model-improvement estimates.",
        "",
        "## SGD single-class check",
        "",
        f"- Best-validation test matrix: `{sgd_best}`. Every image is predicted as Defect.",
        f"- Final test matrix: `{sgd_final}`. Every image is predicted as Normal.",
        "- Both checkpoints therefore have a single-class collapse, in opposite directions.",
        "",
        "## Wall-clock duration",
        "",
    ]
    for row in duration_rows:
        report.append(f"- {row['optimizer']}: {row['wall_seconds']:.0f} seconds ({row['wall_minutes']:.2f} minutes).")
    report.extend([
        "",
        "The pipeline duration includes model construction, 50 training epochs, final and best-checkpoint evaluation, prediction export and checkpoint I/O.",
    ])
    (OUTPUT / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"stage_a_summary=OK output={OUTPUT}")


if __name__ == "__main__":
    main()

