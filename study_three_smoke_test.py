from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from resnet50_repro.core import (
    build_model,
    compile_model,
    configure_seed,
    load_manifest,
    make_dataset,
    sha256_file,
    write_json,
)

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "study_three_split.csv"
DATASET_ROOT = ROOT.parent / "study3_data"
OUTPUT = ROOT / "analysis" / "study_three" / "smoke_test.json"
BATCH_SIZE = 30


def count(variables) -> int:
    return int(sum(np.prod(variable.shape) for variable in variables))


def changed(before, variables) -> set[str]:
    return {
        variable.path
        for variable in variables
        if not np.array_equal(before[variable.path], variable.numpy())
    }


def run_branch(images, labels, initial_weights: Path, fine_tune: bool) -> dict:
    model = build_model("resnet50", fine_tune=fine_tune)
    model.load_weights(initial_weights)
    compile_model(model, "adam", 0.00001 if fine_tune else 0.001)
    backbone = model.get_layer("resnet50")
    backbone_trainable = {variable.path for variable in backbone.trainable_weights}
    backbone_frozen = {variable.path for variable in backbone.weights} - backbone_trainable
    bn_paths = {
        variable.path
        for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.BatchNormalization)
        for variable in layer.weights
    }
    head_paths = {variable.path for variable in model.trainable_weights} - backbone_trainable
    before = {variable.path: variable.numpy().copy() for variable in model.weights}
    metrics = model.train_on_batch(images, labels, return_dict=True)
    changed_all = changed(before, model.weights)
    changed_trainable = changed_all & backbone_trainable
    changed_frozen = changed_all & backbone_frozen
    changed_bn = changed_all & bn_paths
    changed_head = changed_all & head_paths

    if fine_tune:
        unexpected = {path for path in backbone_trainable if "conv5_" not in path or path in bn_paths}
        if unexpected or not changed_trainable:
            raise SystemExit(f"Partial trainable-variable check failed: {sorted(unexpected)[:10]}")
    elif backbone_trainable:
        raise SystemExit(f"Frozen branch has trainable backbone variables: {len(backbone_trainable)}")
    if changed_frozen or changed_bn or not changed_head:
        raise SystemExit(
            f"Update isolation failed: frozen={len(changed_frozen)} "
            f"bn={len(changed_bn)} head={len(changed_head)}"
        )
    return {
        "protocol": "partial" if fine_tune else "official_frozen",
        "metrics": {key: float(value) for key, value in metrics.items()},
        "trainable_parameters": count(model.trainable_weights),
        "non_trainable_parameters": count(model.non_trainable_weights),
        "backbone_trainable_variables": len(backbone_trainable),
        "changed_backbone_trainable_variables": len(changed_trainable),
        "changed_frozen_backbone_variables": len(changed_frozen),
        "batchnorm_variables": len(bn_paths),
        "changed_batchnorm_variables": len(changed_bn),
        "changed_head_variables": len(changed_head),
    }


def main() -> None:
    configure_seed(42)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("Study Three smoke test requires a TensorFlow GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except (ValueError, AttributeError):
        pass

    samples = load_manifest(
        MANIFEST,
        DATASET_ROOT,
        expected_splits={"train": 1089, "val": 159, "test": 309},
        expected_classes={0: 759, 1: 798},
        class_directories={0: "defected", 1: "no_defected"},
    )
    train = [sample for sample in samples if sample.split == "train"]
    images, labels = next(iter(make_dataset(
        train, DATASET_ROOT, BATCH_SIZE, "resnet50", False, 42
    )))
    seed_model = build_model("resnet50", fine_tune=False)
    initial_weights = OUTPUT.parent / "smoke_initial.weights.h5"
    initial_weights.parent.mkdir(parents=True, exist_ok=True)
    seed_model.save_weights(initial_weights)
    frozen = run_branch(images, labels, initial_weights, fine_tune=False)
    partial = run_branch(images, labels, initial_weights, fine_tune=True)
    initial_weights.unlink()
    try:
        memory = tf.config.experimental.get_memory_info("GPU:0")
    except (ValueError, AttributeError):
        memory = {}
    result = {
        "status": "OK",
        "gpu": gpus[0].name,
        "batch_size": int(images.shape[0]),
        "batch_shape": images.shape.as_list(),
        "manifest_sha256": sha256_file(MANIFEST),
        "split_counts": {name: sum(row.split == name for row in samples) for name in ("train", "val", "test")},
        "class_counts": {str(label): sum(row.label == label for row in samples) for label in (0, 1)},
        "start_checkpoint": "fresh paired ImageNet initialization",
        "frozen": frozen,
        "partial": partial,
        "gpu_memory_peak_mib": memory.get("peak", 0) / (1024 * 1024) if memory else None,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, result)
    print(result)


if __name__ == "__main__":
    main()
