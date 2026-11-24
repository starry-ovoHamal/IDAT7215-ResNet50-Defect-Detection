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
    write_json,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "analysis" / "stage_c" / "partial_finetune_smoke_test.json"
DATASET_ROOT = ROOT.parent / "AMdataset" / "dataset"
START_WEIGHTS = ROOT / "runs" / "B1-official-frozen-seed42" / "best-val-loss.weights.h5"


def parameter_count(variables) -> int:
    return int(sum(np.prod(variable.shape) for variable in variables))


def main() -> None:
    configure_seed(42)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("Partial fine-tuning smoke test requires a TensorFlow GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except (ValueError, AttributeError):
        pass

    samples = load_manifest(ROOT / "data" / "study_one_split.csv", DATASET_ROOT)
    training_rows = [row for row in samples if row.split == "train"]
    images, labels = next(iter(make_dataset(
        training_rows,
        DATASET_ROOT,
        batch_size=30,
        preprocessing="resnet50",
        training=False,
        seed=42,
    )))

    model = build_model("resnet50", fine_tune=True)
    model.load_weights(START_WEIGHTS)
    compile_model(model, "adam", 0.00001)
    backbone = model.get_layer("resnet50")

    trainable_backbone_paths = {variable.path for variable in backbone.trainable_weights}
    frozen_backbone_paths = {variable.path for variable in backbone.weights} - trainable_backbone_paths
    bn_paths = {
        variable.path
        for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.BatchNormalization)
        for variable in layer.weights
    }
    unexpected_trainable = sorted(
        path for path in trainable_backbone_paths
        if "conv5_" not in path or path in bn_paths
    )
    if unexpected_trainable:
        raise SystemExit(f"Unexpected trainable backbone variables: {unexpected_trainable[:10]}")
    if not trainable_backbone_paths:
        raise SystemExit("No conv5 backbone variables are trainable")

    before = {variable.path: variable.numpy().copy() for variable in backbone.weights}
    head_before = {variable.path: variable.numpy().copy() for variable in model.trainable_weights if variable.path not in trainable_backbone_paths}
    metrics = model.train_on_batch(images, labels, return_dict=True)
    after = {variable.path: variable.numpy() for variable in backbone.weights}
    head_after = {variable.path: variable.numpy() for variable in model.trainable_weights if variable.path not in trainable_backbone_paths}

    changed_backbone = {path for path in before if not np.array_equal(before[path], after[path])}
    changed_trainable = sorted(trainable_backbone_paths & changed_backbone)
    changed_frozen = sorted(frozen_backbone_paths & changed_backbone)
    changed_bn = sorted(bn_paths & changed_backbone)
    changed_head = sorted(path for path in head_before if not np.array_equal(head_before[path], head_after[path]))

    if not changed_trainable:
        raise SystemExit("No trainable conv5 variable changed")
    if changed_frozen:
        raise SystemExit(f"Frozen backbone variables changed: {changed_frozen[:10]}")
    if changed_bn:
        raise SystemExit(f"BatchNormalization variables/statistics changed: {changed_bn[:10]}")
    if not changed_head:
        raise SystemExit("Classification head did not update")

    try:
        memory = tf.config.experimental.get_memory_info("GPU:0")
    except (ValueError, AttributeError):
        memory = {}
    record = {
        "status": "OK",
        "gpu": gpus[0].name,
        "batch_size": int(images.shape[0]),
        "batch_shape": images.shape.as_list(),
        "start_checkpoint": str(START_WEIGHTS.relative_to(ROOT)),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "model_trainable_parameters": parameter_count(model.trainable_weights),
        "model_non_trainable_parameters": parameter_count(model.non_trainable_weights),
        "backbone_trainable_parameters": parameter_count(backbone.trainable_weights),
        "backbone_non_trainable_parameters": parameter_count(backbone.non_trainable_weights),
        "trainable_backbone_variable_count": len(trainable_backbone_paths),
        "changed_trainable_backbone_variable_count": len(changed_trainable),
        "frozen_backbone_variable_count": len(frozen_backbone_paths),
        "changed_frozen_backbone_variable_count": len(changed_frozen),
        "batchnorm_variable_count": len(bn_paths),
        "changed_batchnorm_variable_count": len(changed_bn),
        "changed_head_variable_count": len(changed_head),
        "gpu_memory_current_bytes": memory.get("current"),
        "gpu_memory_peak_bytes": memory.get("peak"),
        "gpu_memory_peak_mib": memory.get("peak", 0) / (1024 * 1024) if memory else None,
        "changed_trainable_examples": changed_trainable[:10],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, record)
    print(record)


if __name__ == "__main__":
    main()

