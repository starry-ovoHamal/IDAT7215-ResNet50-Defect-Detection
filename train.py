from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from resnet50_repro.core import (
    CLASS_NAMES,
    build_model,
    calculate_metrics,
    compile_model,
    configure_seed,
    environment_record,
    load_manifest,
    make_dataset,
    sha256_file,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["one", "two", "three"], default="one")
    parser.add_argument("--protocol", choices=["reproduction", "official_frozen", "partial"], default="reproduction")
    parser.add_argument("--optimizer", choices=["adam", "sgd", "rmsprop"], default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def write_predictions(path: Path, rows, labels: np.ndarray, probabilities: np.ndarray) -> None:
    predictions = probabilities.argmax(axis=1)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "prediction", "probability_0", "probability_1"])
        for row, label, prediction, probability in zip(rows, labels, predictions, probabilities):
            writer.writerow([row.path, int(label), int(prediction), f"{probability[0]:.10f}", f"{probability[1]:.10f}"])


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    study = {
        "one": {
            "manifest": root / "data" / "study_one_split.csv",
            "dataset_root": root.parent / "AMdataset" / "dataset",
            "expected_splits": {"train": 189, "val": 27, "test": 55},
            "expected_classes": {0: 136, 1: 135},
            "class_directories": {0: "badcylinder", 1: "goodcylinder"},
        },
        "two": {
            "manifest": root / "data" / "study_two_split.csv",
            "dataset_root": root.parent / "AMdataset" / "Augmented_data",
            "expected_splits": {"train": 2111, "val": 308, "test": 598},
            "expected_classes": {0: 947, 1: 2070},
            "class_directories": {0: "Badaug", 1: "Goodaug"},
        },
        "three": {
            "manifest": root / "data" / "study_three_split.csv",
            "dataset_root": root.parent / "study3_data",
            "expected_splits": {"train": 1089, "val": 159, "test": 309},
            "expected_classes": {0: 759, 1: 798},
            "class_directories": {0: "defected", 1: "no_defected"},
        },
    }[args.study]
    manifest = study["manifest"]
    dataset_root = study["dataset_root"]
    run_dir = root / "runs" / args.run_name
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing run: {run_dir}")
    if args.resume and not (run_dir / "training_backup").is_dir():
        raise SystemExit(f"No resumable training backup found: {run_dir / 'training_backup'}")
    if (run_dir / "COMPLETED.json").exists():
        raise SystemExit(f"Run is already complete: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=args.resume)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "run.log", mode="a" if args.resume else "w"),
        ],
    )
    log = logging.getLogger("train")
    configure_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("Training requires a TensorFlow GPU; use scripts/run_gpu.sh")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    samples = load_manifest(
        manifest,
        dataset_root,
        expected_splits=study["expected_splits"],
        expected_classes=study["expected_classes"],
        class_directories=study["class_directories"],
    )
    preprocessing = "divide_255" if args.protocol == "reproduction" else "resnet50"
    fine_tune = args.protocol == "partial"
    grouped = {split: [row for row in samples if row.split == split] for split in ("train", "val", "test")}
    datasets = {
        split: make_dataset(rows, dataset_root, args.batch_size, preprocessing, split == "train", args.seed)
        for split, rows in grouped.items()
    }

    model = build_model(preprocessing, fine_tune=fine_tune)
    if args.initial_weights:
        model.load_weights(args.initial_weights)
    if not args.resume:
        model.save_weights(run_dir / "initial.weights.h5")
    compile_model(model, args.optimizer, args.learning_rate)
    config = {
        **vars(args),
        "initial_weights": str(args.initial_weights) if args.initial_weights else None,
        "preprocessing": preprocessing,
        "image_size": [224, 224],
        "class_mapping": CLASS_NAMES,
        "split_counts": {key: len(value) for key, value in grouped.items()},
        "manifest_sha256": sha256_file(manifest),
        "environment": environment_record(root),
        "trainable_parameters": int(sum(np.prod(v.shape) for v in model.trainable_weights)),
        "non_trainable_parameters": int(sum(np.prod(v.shape) for v in model.non_trainable_weights)),
    }
    if args.resume:
        original = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        immutable = ("study", "protocol", "optimizer", "learning_rate", "seed", "epochs", "batch_size", "preprocessing", "manifest_sha256")
        mismatches = {key: (original.get(key), config.get(key)) for key in immutable if original.get(key) != config.get(key)}
        if mismatches:
            raise SystemExit(f"Resume configuration mismatch: {mismatches}")
        write_json(run_dir / "resume_environment.json", config["environment"])
    else:
        write_json(run_dir / "config.json", config)
    log.info("configuration=%s", config)

    best_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        run_dir / "best-val-loss.weights.h5",
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
    )
    if args.resume and (run_dir / "history.csv").is_file():
        with (run_dir / "history.csv").open(newline="", encoding="utf-8") as handle:
            prior_rows = list(csv.DictReader(handle))
        prior_losses = [float(row["val_loss"]) for row in prior_rows if row.get("val_loss")]
        if prior_losses:
            best_checkpoint.best = min(prior_losses)
    callbacks = [
        tf.keras.callbacks.CSVLogger(run_dir / "history.csv", append=args.resume),
        best_checkpoint,
        tf.keras.callbacks.BackupAndRestore(
            backup_dir=run_dir / "training_backup",
            save_freq="epoch",
            delete_checkpoint=False,
        ),
    ]
    history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    model.save_weights(run_dir / "final.weights.h5")
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as handle:
        history_rows = list(csv.DictReader(handle))
    full_history = {
        key: [int(row[key]) if key == "epoch" else float(row[key]) for row in history_rows]
        for key in (history_rows[0].keys() if history_rows else [])
    }
    write_json(run_dir / "history.json", full_history)

    all_metrics = {}
    for split in ("train", "val", "test"):
        evaluation_dataset = make_dataset(grouped[split], dataset_root, args.batch_size, preprocessing, False, args.seed)
        evaluation = model.evaluate(evaluation_dataset, verbose=0, return_dict=True)
        probabilities = model.predict(evaluation_dataset, verbose=0)
        labels = np.array([row.label for row in grouped[split]], dtype=np.int32)
        metrics = calculate_metrics(labels, probabilities, evaluation["loss"])
        all_metrics[split] = metrics
        write_predictions(run_dir / f"predictions_{split}.csv", grouped[split], labels, probabilities)
        log.info("%s_metrics=%s", split, metrics)
    write_json(run_dir / "metrics.json", all_metrics)

    model.load_weights(run_dir / "best-val-loss.weights.h5")
    best_metrics = {}
    for split in ("train", "val", "test"):
        evaluation_dataset = make_dataset(grouped[split], dataset_root, args.batch_size, preprocessing, False, args.seed)
        evaluation = model.evaluate(evaluation_dataset, verbose=0, return_dict=True)
        probabilities = model.predict(evaluation_dataset, verbose=0)
        labels = np.array([row.label for row in grouped[split]], dtype=np.int32)
        best_metrics[split] = calculate_metrics(labels, probabilities, evaluation["loss"])
        write_predictions(run_dir / f"predictions_best_val_loss_{split}.csv", grouped[split], labels, probabilities)
    write_json(run_dir / "metrics_best_val_loss.json", best_metrics)
    write_json(run_dir / "COMPLETED.json", {
        "status": "complete",
        "epochs": args.epochs,
        "best_checkpoint": "best-val-loss.weights.h5",
        "final_checkpoint": "final.weights.h5",
        "checkpoint_selection": "validation loss only",
    })
    log.info("completed run_dir=%s", run_dir)


if __name__ == "__main__":
    main()

