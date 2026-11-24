from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from resnet50_repro.core import (
    build_model,
    calculate_metrics,
    configure_seed,
    load_manifest,
    make_dataset,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["reproduction", "official_frozen", "partial"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=30)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    output = args.output_dir.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite evaluation directory: {output}")
    output.mkdir(parents=True)
    configure_seed(args.seed)
    if not tf.config.list_physical_devices("GPU"):
        raise SystemExit("Evaluation requires a TensorFlow GPU; use scripts/run_gpu.sh")

    preprocessing = "divide_255" if args.protocol == "reproduction" else "resnet50"
    model = build_model(preprocessing, fine_tune=args.protocol == "partial")
    model.load_weights(args.weights)
    model.compile(loss="sparse_categorical_crossentropy")

    dataset_root = root.parent / "AMdataset" / "dataset"
    samples = load_manifest(root / "data" / "study_one_split.csv", dataset_root)
    metrics = {}
    for split in ("train", "val", "test"):
        rows = [row for row in samples if row.split == split]
        dataset = make_dataset(rows, dataset_root, args.batch_size, preprocessing, False, args.seed)
        loss = float(model.evaluate(dataset, verbose=0))
        probabilities = model.predict(dataset, verbose=0)
        labels = np.array([row.label for row in rows], dtype=np.int32)
        metrics[split] = calculate_metrics(labels, probabilities, loss)
        with (output / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label", "prediction", "probability_0", "probability_1"])
            for row, label, probability in zip(rows, labels, probabilities):
                writer.writerow([
                    row.path,
                    int(label),
                    int(probability.argmax()),
                    f"{probability[0]:.10f}",
                    f"{probability[1]:.10f}",
                ])
    write_json(output / "metrics.json", metrics)
    print(f"evaluation=OK output={output}")


if __name__ == "__main__":
    main()

