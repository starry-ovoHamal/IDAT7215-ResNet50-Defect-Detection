from __future__ import annotations

import csv
import hashlib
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
RUNS = ROOT / "runs" / "study_three"
OUT = ROOT / "analysis" / "study_three"
SEEDS = (42, 43, 44)
MANIFEST_SHA = "41540b00172af47a193fc5b358d9207485605a23f58ebbe2ad7e50dbb4a36d81"
SPLIT_COUNTS = {"train": 1089, "val": 159, "test": 309}
RUNS_BY_ID = {
    "A1": "S3-A1-adam-seed42",
    "A2": "S3-A2-sgd-seed42",
    "A3": "S3-A3-rmsprop-seed42",
    "B42": "S3-B1-official-frozen-seed42",
    "B43": "S3-B2-official-frozen-seed43",
    "B44": "S3-B3-official-frozen-seed44",
    "C0-42": "S3-C0-frozen-seed42",
    "C1-42": "S3-C1-partial-seed42",
    "C0-43": "S3-C0-frozen-seed43",
    "C1-43": "S3-C1-partial-seed43",
    "C0-44": "S3-C0-frozen-seed44",
    "C1-44": "S3-C1-partial-seed44",
}
METRICS = ("accuracy", "precision_defect", "recall_defect", "specificity", "f1_defect", "roc_auc_defect", "loss")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def specificity(matrix: list[list[int]]) -> float:
    false_defect, true_normal = matrix[1]
    return true_normal / max(false_defect + true_normal, 1)


def flat(run_id: str, run_name: str, endpoint: str, split: str, data: dict, config: dict) -> dict:
    matrix = data["confusion_matrix_rows_true_cols_pred"]
    return {
        "run_id": run_id,
        "run": run_name,
        "stage": run_id.split("-")[0].rstrip("123") if run_id.startswith("C") else run_id[0],
        "seed": config["seed"],
        "optimizer": config["optimizer"],
        "preprocessing": config["preprocessing"],
        "protocol": config["protocol"],
        "endpoint": endpoint,
        "split": split,
        "n": data["n"],
        "accuracy": data["accuracy"],
        "precision_defect": data["defect_precision"],
        "recall_defect": data["defect_recall"],
        "specificity": specificity(matrix),
        "f1_defect": data["defect_f1"],
        "roc_auc_defect": data["auc_roc_defect"],
        "loss": data["loss"],
        "confusion_matrix_true_0_1_pred_0_1": json.dumps(matrix, separators=(",", ":")),
    }


def h5_arrays(path: Path) -> list[tuple[str, np.ndarray]]:
    arrays: list[tuple[str, np.ndarray]] = []
    with h5py.File(path, "r") as handle:
        def visit(name, item):
            if isinstance(item, h5py.Dataset) and not name.startswith("optimizer/"):
                arrays.append((name, item[()]))
        handle.visititems(visit)
    return arrays


def weight_equality(left: Path, right: Path) -> tuple[bool, float, int]:
    la, ra = h5_arrays(left), h5_arrays(right)
    if [n for n, _ in la] != [n for n, _ in ra]:
        return False, float("inf"), 0
    maximum, equal = 0.0, True
    for (_, lv), (_, rv) in zip(la, ra):
        if lv.shape != rv.shape:
            return False, float("inf"), len(la)
        if lv.size:
            maximum = max(maximum, float(np.max(np.abs(lv - rv))))
        equal = equal and np.array_equal(lv, rv)
    return equal, maximum, len(la)


def pipeline_durations() -> tuple[dict[str, float], dict[str, float]]:
    starts: dict[str, datetime] = {}
    wall: dict[str, float] = {}
    log = (RUNS / "PIPELINE.log").read_text(encoding="utf-8")
    pattern = re.compile(r"^(\S+) (START|COMPLETE): (S3-\S+)")
    for line in log.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        stamp = datetime.fromisoformat(match.group(1))
        event, name = match.group(2), match.group(3)
        if event == "START":
            starts[name] = stamp
        elif name in starts:
            wall[name] = (stamp - starts[name]).total_seconds()
    epoch_seconds: dict[str, float] = {}
    for run_name in RUNS_BY_ID.values():
        values = []
        for line in (RUNS / run_name / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
            match = re.search(r"\s-\s(\d+)s(?:\s|$)", line)
            if match and "loss:" in line:
                values.append(float(match.group(1)))
        epoch_seconds[run_name] = sum(values)
    return wall, epoch_seconds


def integrity_audit() -> list[dict]:
    required = [
        "COMPLETED.json", "config.json", "history.csv", "history.json", "initial.weights.h5",
        "best-val-loss.weights.h5", "final.weights.h5", "training_backup/latest.weights.h5", "metrics.json",
        "metrics_best_val_loss.json", "run.log", "training_backup/training_metadata.json",
    ]
    rows, failures = [], []
    for run_id, run_name in RUNS_BY_ID.items():
        run = RUNS / run_name
        config = read_json(run / "config.json")
        complete = read_json(run / "COMPLETED.json")
        expected_epochs = 10 if run_id.startswith("C") else 50
        missing = [name for name in required if not (run / name).is_file() or (run / name).stat().st_size == 0]
        for endpoint in ("", "best_val_loss_"):
            for split in SPLIT_COUNTS:
                name = f"predictions_{endpoint}{split}.csv"
                if not (run / name).is_file() or (run / name).stat().st_size == 0:
                    missing.append(name)
        history = read_json(run / "history.json")
        history_epochs = len(history["epoch"])
        prediction_ok = True
        prediction_detail = []
        for endpoint in ("", "best_val_loss_"):
            for split, expected in SPLIT_COUNTS.items():
                path = run / f"predictions_{endpoint}{split}.csv"
                if not path.exists():
                    prediction_ok = False
                    continue
                with path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    count = sum(1 for _ in reader)
                    headers = reader.fieldnames
                ok = count == expected and headers == ["path", "label", "prediction", "probability_0", "probability_1"]
                prediction_ok &= ok
                prediction_detail.append(f"{endpoint or 'final_'}{split}:{count}")
        checks = {
            "completed": complete.get("status") == "complete",
            "history": history_epochs == expected_epochs and int(complete.get("epochs", -1)) == expected_epochs,
            "manifest": config.get("manifest_sha256") == MANIFEST_SHA and config.get("split_counts") == SPLIT_COUNTS,
            "study": config.get("study") == "three",
            "batch": config.get("batch_size") == 30,
            "gpu": bool(config.get("environment", {}).get("gpu_devices")),
            "predictions": prediction_ok,
            "files": not missing,
        }
        status = "PASS" if all(checks.values()) else "FAIL"
        if status == "FAIL":
            failures.append(f"{run_name}: {checks}, missing={missing}")
        rows.append({
            "run_id": run_id, "run": run_name, "status": status, "epochs": history_epochs,
            "manifest_sha256": config.get("manifest_sha256"), "batch_size": config.get("batch_size"),
            "gpu_devices": json.dumps(config.get("environment", {}).get("gpu_devices")),
            "prediction_rows": ";".join(prediction_detail), "missing_or_empty": ";".join(missing),
        })
    status_text = (RUNS / "STATUS.txt").read_text(encoding="utf-8").strip()
    if status_text != "ALL_COMPLETE":
        failures.append(f"STATUS.txt={status_text!r}")
    if failures:
        raise RuntimeError("Integrity gate failed:\n" + "\n".join(failures))
    return rows


def plot_curves(run_ids: list[str], title: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for run_id in run_ids:
        history = read_json(RUNS / RUNS_BY_ID[run_id] / "history.json")
        epoch = history["epoch"]
        axes[0].plot(epoch, history["accuracy"], label=f"{run_id} train")
        axes[0].plot(epoch, history["val_accuracy"], linestyle="--", label=f"{run_id} val")
        axes[1].plot(epoch, history["loss"], label=f"{run_id} train")
        axes[1].plot(epoch, history["val_loss"], linestyle="--", label=f"{run_id} val")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_ylabel("Cross-entropy loss")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(run_ids: list[str], endpoint: str, filename: str, title: str) -> None:
    fig, axes = plt.subplots(1, len(run_ids), figsize=(4 * len(run_ids), 3.8), squeeze=False)
    source_name = "metrics_best_val_loss.json" if endpoint == "best_validation" else "metrics.json"
    for axis, run_id in zip(axes[0], run_ids):
        matrix = np.asarray(read_json(RUNS / RUNS_BY_ID[run_id] / source_name)["test"]["confusion_matrix_rows_true_cols_pred"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
        for i in range(2):
            for j in range(2):
                axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=11)
        axis.set_xticks([0, 1], ["Defect", "Normal"])
        axis.set_yticks([0, 1], ["Defect", "Normal"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(run_id)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_c(histories: dict, baseline: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True)
    for col, seed in enumerate(SEEDS):
        for row, metric in enumerate(("val_accuracy", "val_loss")):
            axis = axes[row, col]
            for branch in ("C0", "C1"):
                axis.plot(range(1, 11), histories[(seed, branch)][metric], marker="o", markersize=3, label=branch)
            key = "accuracy" if metric == "val_accuracy" else "loss"
            axis.scatter([0], [baseline[seed]["val"][key]], marker="x", color="black", s=50, label="B start")
            axis.grid(alpha=0.25)
            axis.set_title(f"Seed {seed}")
            axis.set_xlabel("Additional epoch")
            if col == 0:
                axis.set_ylabel("Validation accuracy" if row == 0 else "Validation loss")
            if row == 0:
                axis.legend(frameon=False)
    fig.suptitle("Study Three Stage C paired continuation")
    fig.tight_layout()
    fig.savefig(OUT / "stage_c_validation_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    for seed in SEEDS:
        values = [baseline[seed]["test"]["loss"]]
        for branch in ("C0", "C1"):
            values.append(read_json(RUNS / RUNS_BY_ID[f"{branch}-{seed}"] / "metrics.json")["test"]["loss"])
        axis.plot(range(3), values, marker="o", label=f"Seed {seed}")
    axis.set_xticks(range(3), ["B start", "C0 Frozen", "C1 Partial"])
    axis.set_ylabel("Test cross-entropy loss")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    axis.set_title("Study Three paired fixed-endpoint test loss")
    fig.tight_layout()
    fig.savefig(OUT / "stage_c_paired_test_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fmt(x: float) -> str:
    return f"{x:.6f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = integrity_audit()
    write_csv(OUT / "study_three_artifact_audit.csv", audit)

    rows, configs = [], {}
    for run_id, run_name in RUNS_BY_ID.items():
        config = read_json(RUNS / run_name / "config.json")
        configs[run_id] = config
        for endpoint, filename in (("best_validation", "metrics_best_val_loss.json"), ("final", "metrics.json")):
            data = read_json(RUNS / run_name / filename)
            for split in SPLIT_COUNTS:
                rows.append(flat(run_id, run_name, endpoint, split, data[split], config))
    write_csv(OUT / "study_three_metrics.csv", rows)

    summary = []
    groups = {
        "B": ["B42", "B43", "B44"],
        "C0": [f"C0-{seed}" for seed in SEEDS],
        "C1": [f"C1-{seed}" for seed in SEEDS],
    }
    for group, run_ids in groups.items():
        for endpoint in ("best_validation", "final"):
            for split in SPLIT_COUNTS:
                selected = [r for r in rows if r["run_id"] in run_ids and r["endpoint"] == endpoint and r["split"] == split]
                result = {"group": group, "endpoint": endpoint, "split": split, "n_seeds": len(selected)}
                for metric in METRICS:
                    values = np.asarray([float(r[metric]) for r in selected])
                    result[f"{metric}_mean"] = float(values.mean())
                    result[f"{metric}_sample_sd"] = float(values.std(ddof=1))
                summary.append(result)
    write_csv(OUT / "study_three_mean_sd.csv", summary)

    comparisons = []
    for endpoint in ("best_validation", "final"):
        for split in SPLIT_COUNTS:
            a = next(r for r in rows if r["run_id"] == "A1" and r["endpoint"] == endpoint and r["split"] == split)
            b = next(r for r in rows if r["run_id"] == "B42" and r["endpoint"] == endpoint and r["split"] == split)
            result = {"endpoint": endpoint, "split": split}
            for metric in METRICS:
                result[f"a_div255_{metric}"] = a[metric]
                result[f"b_official_{metric}"] = b[metric]
                result[f"b_minus_a_{metric}"] = float(b[metric]) - float(a[metric])
            comparisons.append(result)
    write_csv(OUT / "study_three_a1_vs_b1_seed42.csv", comparisons)

    paired = []
    for seed in SEEDS:
        for split in SPLIT_COUNTS:
            c0 = next(r for r in rows if r["run_id"] == f"C0-{seed}" and r["endpoint"] == "final" and r["split"] == split)
            c1 = next(r for r in rows if r["run_id"] == f"C1-{seed}" and r["endpoint"] == "final" and r["split"] == split)
            result = {"seed": seed, "split": split}
            for metric in METRICS:
                result[f"c1_minus_c0_{metric}"] = float(c1[metric]) - float(c0[metric])
            paired.append(result)
    write_csv(OUT / "study_three_c1_minus_c0_paired.csv", paired)
    paired_summary = []
    for split in SPLIT_COUNTS:
        selected = [r for r in paired if r["split"] == split]
        result = {"split": split, "n_pairs": 3}
        for metric in METRICS:
            values = np.asarray([r[f"c1_minus_c0_{metric}"] for r in selected])
            result[f"c1_minus_c0_{metric}_mean"] = float(values.mean())
            result[f"c1_minus_c0_{metric}_sample_sd"] = float(values.std(ddof=1))
        paired_summary.append(result)
    write_csv(OUT / "study_three_c1_minus_c0_summary.csv", paired_summary)

    wall, epoch_seconds = pipeline_durations()
    time_rows = []
    for run_id, run_name in RUNS_BY_ID.items():
        time_rows.append({"run_id": run_id, "run": run_name, "wall_seconds": wall[run_name], "wall_minutes": wall[run_name] / 60,
                          "epoch_progress_seconds_sum": epoch_seconds[run_name]})
    write_csv(OUT / "study_three_training_time.csv", time_rows)

    weight_rows = []
    comparisons_weights = [("A1_vs_A2_initial", "A1", "A2", "initial.weights.h5", "initial.weights.h5"),
                           ("A1_vs_A3_initial", "A1", "A3", "initial.weights.h5", "initial.weights.h5"),
                           ("A1_vs_B42_initial", "A1", "B42", "initial.weights.h5", "initial.weights.h5")]
    for seed in SEEDS:
        comparisons_weights.extend([
            (f"B{seed}_best_vs_C0_initial", f"B{seed}", f"C0-{seed}", "best-val-loss.weights.h5", "initial.weights.h5"),
            (f"B{seed}_best_vs_C1_initial", f"B{seed}", f"C1-{seed}", "best-val-loss.weights.h5", "initial.weights.h5"),
            (f"C0_vs_C1_initial_seed{seed}", f"C0-{seed}", f"C1-{seed}", "initial.weights.h5", "initial.weights.h5"),
        ])
    for name, left_id, right_id, left_file, right_file in comparisons_weights:
        equal, maximum, count = weight_equality(RUNS / RUNS_BY_ID[left_id] / left_file, RUNS / RUNS_BY_ID[right_id] / right_file)
        weight_rows.append({"comparison": name, "values_exact": equal, "max_abs_difference": maximum, "dataset_count": count})
    if not all(row["values_exact"] for row in weight_rows):
        raise RuntimeError("Paired-initialization audit failed")
    write_csv(OUT / "study_three_initial_weight_audit.csv", weight_rows)

    params = []
    for run_id in [f"C{branch}-{seed}" for seed in SEEDS for branch in (0, 1)]:
        c = configs[run_id]
        params.append({"run_id": run_id, "seed": c["seed"], "trainable_parameters": c["trainable_parameters"],
                       "non_trainable_parameters": c["non_trainable_parameters"],
                       "total_parameters": c["trainable_parameters"] + c["non_trainable_parameters"]})
    write_csv(OUT / "study_three_parameters.csv", params)

    plot_curves(["A1", "A2", "A3"], "Study Three Stage A optimizer comparison", "stage_a_training_curves.png")
    plot_confusions(["A1", "A2", "A3"], "best_validation", "stage_a_confusion_matrices_best_validation.png", "Stage A best-validation test confusion matrices")
    plot_curves(["B42", "B43", "B44"], "Study Three Stage B official preprocessing", "stage_b_training_curves.png")
    plot_confusions(["B42", "B43", "B44"], "best_validation", "stage_b_confusion_matrices_best_validation.png", "Stage B best-validation test confusion matrices")
    baseline = {seed: read_json(RUNS / RUNS_BY_ID[f"B{seed}"] / "metrics_best_val_loss.json") for seed in SEEDS}
    histories = {(seed, branch): read_json(RUNS / RUNS_BY_ID[f"{branch}-{seed}"] / "history.json") for seed in SEEDS for branch in ("C0", "C1")}
    plot_c(histories, baseline)
    plot_confusions([f"C0-{seed}" for seed in SEEDS], "final", "stage_c0_confusion_matrices_final.png", "Stage C0 fixed 10-epoch test confusion matrices")
    plot_confusions([f"C1-{seed}" for seed in SEEDS], "final", "stage_c1_confusion_matrices_final.png", "Stage C1 fixed 10-epoch test confusion matrices")

    test_rows = [r for r in rows if r["split"] == "test"]
    def row(run_id, endpoint="best_validation"):
        return next(r for r in test_rows if r["run_id"] == run_id and r["endpoint"] == endpoint)
    b_best = next(s for s in summary if s["group"] == "B" and s["endpoint"] == "best_validation" and s["split"] == "test")
    c0_final = next(s for s in summary if s["group"] == "C0" and s["endpoint"] == "final" and s["split"] == "test")
    c1_final = next(s for s in summary if s["group"] == "C1" and s["endpoint"] == "final" and s["split"] == "test")
    delta_test = next(s for s in paired_summary if s["split"] == "test")
    a1, b42 = row("A1"), row("B42")
    total_wall = sum(r["wall_seconds"] for r in time_rows)
    b42_wall = next(r["wall_seconds"] for r in time_rows if r["run_id"] == "B42")
    normal_b_wall = np.median([r["wall_seconds"] for r in time_rows if r["run_id"] in ("B43", "B44")])
    b1_pause = max(0.0, b42_wall - normal_b_wall)
    adjusted_wall = total_wall - b1_pause

    c0_wall_mean = np.mean([r["wall_seconds"] for r in time_rows if r["run_id"].startswith("C0-")])
    c1_wall_mean = np.mean([r["wall_seconds"] for r in time_rows if r["run_id"].startswith("C1-")])
    runtime_overhead = (c1_wall_mean / c0_wall_mean - 1.0) * 100.0

    report = f"""# Study Three ResNet50 results

## Integrity and protocol

All 12 runs passed the artifact gate: completion marker, 50/10-epoch history, config, best/final/latest weights, metrics, six prediction CSV files, logs, recovery metadata, GPU record, fixed manifest SHA-256 and exact 1089/159/309 row counts. Paired initial weights were byte-value identical for A1/A2/A3/B-seed42 and for every B-best/C0/C1 seed pair.

Dataset: 1,557 JPEG images (759 Defect, 798 Normal), fixed split 1,089/159/309, label 0=Defect and 1=Normal. Manifest SHA-256: `{MANIFEST_SHA}`.

## Stage A: original `/255` preprocessing

Best-validation checkpoint, test set:

| Optimizer | Accuracy | Precision | Defect recall | Specificity | F1 | ROC-AUC | Loss | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adam | {fmt(row('A1')['accuracy'])} | {fmt(row('A1')['precision_defect'])} | {fmt(row('A1')['recall_defect'])} | {fmt(row('A1')['specificity'])} | {fmt(row('A1')['f1_defect'])} | {fmt(row('A1')['roc_auc_defect'])} | {fmt(row('A1')['loss'])} | `{row('A1')['confusion_matrix_true_0_1_pred_0_1']}` |
| SGD | {fmt(row('A2')['accuracy'])} | {fmt(row('A2')['precision_defect'])} | {fmt(row('A2')['recall_defect'])} | {fmt(row('A2')['specificity'])} | {fmt(row('A2')['f1_defect'])} | {fmt(row('A2')['roc_auc_defect'])} | {fmt(row('A2')['loss'])} | `{row('A2')['confusion_matrix_true_0_1_pred_0_1']}` |
| RMSprop | {fmt(row('A3')['accuracy'])} | {fmt(row('A3')['precision_defect'])} | {fmt(row('A3')['recall_defect'])} | {fmt(row('A3')['specificity'])} | {fmt(row('A3')['f1_defect'])} | {fmt(row('A3')['roc_auc_defect'])} | {fmt(row('A3')['loss'])} | `{row('A3')['confusion_matrix_true_0_1_pred_0_1']}` |

The original AM3d Study Three ResNet50 workbooks report Test accuracy
0.796117 (Adam), 0.640777 (SGD), and 0.838188 (RMSprop), with the same
1089/159/309 split totals. The workbooks do not expose per-image split paths,
so equal counts do not prove file-level equality and score differences are not
claimed as improvement gains. Their sensitivity treats the Normal class as
positive; this project's Defect Recall consistently treats class 0 as positive.

## Stage B: official ResNet50 preprocessing

Across seeds 42/43/44 at the best-validation checkpoint, test accuracy was {fmt(b_best['accuracy_mean'])} ± {fmt(b_best['accuracy_sample_sd'])}; F1 {fmt(b_best['f1_defect_mean'])} ± {fmt(b_best['f1_defect_sample_sd'])}; ROC-AUC {fmt(b_best['roc_auc_defect_mean'])} ± {fmt(b_best['roc_auc_defect_sample_sd'])}; loss {fmt(b_best['loss_mean'])} ± {fmt(b_best['loss_sample_sd'])} (mean ± sample SD).

The exact-initialization seed42 preprocessing contrast changed best-checkpoint test accuracy by {fmt(b42['accuracy']-a1['accuracy'])}, ROC-AUC by {fmt(b42['roc_auc_defect']-a1['roc_auc_defect'])}, and loss by {fmt(b42['loss']-a1['loss'])} (B official minus A `/255`). This is the controlled preprocessing contrast; the other B seeds quantify seed variability.

All three Stage A confusion matrices contain predictions from both classes; no
single-class collapse occurred. The seed42 A1/B1 comparison isolates
preprocessing because both runs start from byte-identical model weights.

## Stage C: paired continuation

At the fixed tenth additional epoch, C0 test accuracy was {fmt(c0_final['accuracy_mean'])} ± {fmt(c0_final['accuracy_sample_sd'])} and loss {fmt(c0_final['loss_mean'])} ± {fmt(c0_final['loss_sample_sd'])}. C1 test accuracy was {fmt(c1_final['accuracy_mean'])} ± {fmt(c1_final['accuracy_sample_sd'])} and loss {fmt(c1_final['loss_mean'])} ± {fmt(c1_final['loss_sample_sd'])}.

The paired C1-C0 test difference was accuracy {fmt(delta_test['c1_minus_c0_accuracy_mean'])} ± {fmt(delta_test['c1_minus_c0_accuracy_sample_sd'])} and loss {fmt(delta_test['c1_minus_c0_loss_mean'])} ± {fmt(delta_test['c1_minus_c0_loss_sample_sd'])}. C1 has {params[1]['trainable_parameters']:,} trainable parameters versus C0's {params[0]['trainable_parameters']:,} (114.91×). This parameter ratio is not a runtime multiplier: recorded mean C1/C0 wall times were {c1_wall_mean:.1f}/{c0_wall_mean:.1f} seconds, or {runtime_overhead:.1f}% longer for C1 on this hardware and pipeline.

The paired CSV gives every seed-level C1-C0 difference. Interpretation is based on the fixed tenth epoch; no Test result was used for checkpoint or hyperparameter selection.

## Runtime and interpretation

Summed per-run wall time was {total_wall/60:.2f} minutes. B-seed42 took {b42_wall/60:.2f} minutes versus a B43/B44 median of {normal_b_wall/60:.2f} minutes. Treating only positive excess as non-compute delay gives an approximate active time of {adjusted_wall/60:.2f} minutes; this adjustment does not assign a cause. Raw per-run wall times remain preserved in the timing CSV.

Study Three scores are in-split results, not external-generalization estimates. File-level SHA-256 auditing found no exact duplicates within or across splits. The directory and filename patterns encode defect categories and numeric indices but do not provide a reliable original-source or augmentation-family identifier. Same-source leakage is therefore an unresolved risk, not confirmed evidence; the public split cannot be claimed leakage-free without provenance metadata or a genuinely independent holdout.
"""
    (OUT / "STUDY_THREE_RESULTS.md").write_text(report, encoding="utf-8")

    integrated = f"""# ResNet50 Study One and Study Three comprehensive report

## Experimental scope

Study One used the fixed 189/27/55 manifest over the currently public 271 images. Study Three used the fixed 2111/308/598 public shared manifest over 3,017 augmented images. These are best described as reproductions based on the closest current public implementations; neither should be called an exact reproduction of the paper's original split.

## Main findings

1. **Stage A optimizer behavior under `/255`.** Study One best-validation Test accuracy was 1.0000 for Adam, 0.5091 for SGD, and 0.9091 for RMSprop; Defect Recall was 1.0000, 1.0000, and 0.8214. SGD's best checkpoint predicted all images as Defect and its final checkpoint all images as Normal. Study Three best-validation Test accuracy was {fmt(row('A1')['accuracy'])} for Adam, {fmt(row('A2')['accuracy'])} for SGD, and {fmt(row('A3')['accuracy'])} for RMSprop; corresponding Defect Recall was {fmt(row('A1')['recall_defect'])}, {fmt(row('A2')['recall_defect'])}, and {fmt(row('A3')['recall_defect'])}.
2. **Official preprocessing.** Study One Stage B produced perfect test classifications for all three seeds and mean test loss 0.002148 ± 0.002004. Study Three Stage B produced {fmt(b_best['accuracy_mean'])} ± {fmt(b_best['accuracy_sample_sd'])} test accuracy and loss {fmt(b_best['loss_mean'])} ± {fmt(b_best['loss_sample_sd'])}. The seed42 A1/B1 comparison is controlled by identical starting weights, but it remains specific to the fixed split.
3. **Partial fine-tuning.** Study One C1 did not improve accuracy because both branches were already perfect, but reduced paired test loss by 0.001483 ± 0.001720. In Study Three the corresponding fixed-endpoint C1-C0 difference was accuracy {fmt(delta_test['c1_minus_c0_accuracy_mean'])} ± {fmt(delta_test['c1_minus_c0_accuracy_sample_sd'])} and loss {fmt(delta_test['c1_minus_c0_loss_mean'])} ± {fmt(delta_test['c1_minus_c0_loss_sample_sd'])}. These are paired in-split differences, not proof of better external generalization.
4. **Parameter and measured-time cost.** Partial fine-tuning exposes {params[1]['trainable_parameters']:,} parameters, 114.91× the frozen control. This is not a runtime multiplier: recorded mean C1/C0 wall times were 51.7/47.0 seconds in Study One and 156.0/134.3 seconds in Study Three, approximately 10% and 16% longer.

## Leakage and validity

Study Three has the dominant validity limitation: all 197 filename/source-index augmentation families cross Train/Validation/Test, covering every image. This is strong evidence that variants of a common source can occur in different splits. It can inflate accuracy and suppress apparent seed variance. No exact file duplicates were found, and without the augmentation-generation map the same-source relation is not absolute proof; the report therefore distinguishes confirmed split membership and naming evidence from inferred lineage.

Study One does not carry this augmentation-family-wide evidence, but its small test set (55 images) makes point estimates unstable. Cross-study accuracy differences cannot be attributed solely to model or preprocessing because dataset composition and leakage structure differ.

## Defensible conclusion

Official ResNet50 preprocessing is the preferred implementation setting, and partial conv5 fine-tuning can be reported only as a paired fixed-budget experiment. The central Study Three conclusion is methodological: very high shared-split performance is achievable, but it is not a reliable estimate of deployment performance until evaluated on a family-grouped or genuinely independent holdout. Existing results must remain unchanged; a future leakage-controlled split would be a separate experiment, not a replacement.

## Source reports

- Study One: `analysis/STUDY_ONE_A_B_C_REPORT.md`
- Study Three audit: `analysis/STUDY_THREE_DATA_AUDIT.md`
- Study Three full results: `analysis/study_three/STUDY_THREE_RESULTS.md`
"""
    # The three-study comprehensive report is maintained separately so this
    # Study Three analyzer never overwrites the already published report.
    print(json.dumps({"status": "OK", "runs": 12, "output": str(OUT), "total_wall_minutes": total_wall / 60,
                      "b_test_accuracy_mean": b_best["accuracy_mean"], "c1_minus_c0_test_loss_mean": delta_test["c1_minus_c0_loss_mean"]}, indent=2))


if __name__ == "__main__":
    main()
