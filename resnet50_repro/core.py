from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)
CLASS_NAMES = {0: "Defect", 1: "Normal"}
EXPECTED_SPLITS = {"train": 189, "val": 27, "test": 55}
EXPECTED_CLASSES = {0: 136, 1: 135}


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    split: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_manifest(
    manifest_path: Path,
    dataset_root: Path,
    *,
    expected_splits: dict[str, int] | None = None,
    expected_classes: dict[int, int] | None = None,
    class_directories: dict[int, str] | None = None,
) -> list[Sample]:
    expected_splits = expected_splits or EXPECTED_SPLITS
    expected_classes = expected_classes or EXPECTED_CLASSES
    class_directories = class_directories or {0: "badcylinder", 1: "goodcylinder"}
    samples: list[Sample] = []
    seen: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "class_id", "split"}
        if set(reader.fieldnames or []) != required:
            raise ValueError(f"Unexpected manifest columns: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=2):
            relpath = Path(row["path"]).as_posix()
            class_id = int(row["class_id"])
            split_text = row["split"].strip().lower()
            split = "val" if split_text == "validation" else split_text
            if class_id not in CLASS_NAMES:
                raise ValueError(f"Line {row_number}: invalid class_id {class_id}")
            expected_text = class_directories[class_id]
            if row["label"] != expected_text or not relpath.startswith(expected_text + "/"):
                raise ValueError(f"Line {row_number}: path/label/class mismatch")
            if split not in expected_splits:
                raise ValueError(f"Line {row_number}: invalid split {split}")
            if relpath in seen:
                raise ValueError(f"Line {row_number}: duplicate path {relpath}")
            if not (dataset_root / relpath).is_file():
                raise FileNotFoundError(dataset_root / relpath)
            seen.add(relpath)
            samples.append(Sample(relpath, class_id, split))

    split_counts = {name: sum(s.split == name for s in samples) for name in expected_splits}
    class_counts = {label: sum(s.label == label for s in samples) for label in CLASS_NAMES}
    if split_counts != expected_splits:
        raise ValueError(f"Split counts {split_counts}, expected {expected_splits}")
    if class_counts != expected_classes:
        raise ValueError(f"Class counts {class_counts}, expected {expected_classes}")

    disk_images = {
        path.relative_to(dataset_root).as_posix()
        for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if disk_images != seen:
        missing = sorted(disk_images - seen)
        extra = sorted(seen - disk_images)
        raise ValueError(f"Manifest/dataset mismatch; unlisted={missing}, missing={extra}")
    return samples


def configure_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _load_image(path: tf.Tensor, label: tf.Tensor, preprocessing: str):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE, method="bilinear", antialias=False)
    image = tf.cast(image, tf.float32)
    if preprocessing == "divide_255":
        image = image / 255.0
    elif preprocessing == "resnet50":
        image = tf.keras.applications.resnet50.preprocess_input(image)
    else:
        raise ValueError(f"Unsupported preprocessing: {preprocessing}")
    return image, label


def make_dataset(
    samples: Iterable[Sample],
    dataset_root: Path,
    batch_size: int,
    preprocessing: str,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    rows = list(samples)
    paths = [str(dataset_root / row.path) for row in rows]
    labels = [row.label for row in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)
    if training:
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: _load_image(path, label, preprocessing),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def build_model(preprocessing: str, fine_tune: bool = False) -> tf.keras.Model:
    inputs = tf.keras.Input((*IMAGE_SIZE, 3), name="image")
    backbone = tf.keras.applications.ResNet50(
        weights="imagenet", include_top=False, input_tensor=inputs
    )
    backbone.trainable = fine_tune
    if fine_tune:
        for layer in backbone.layers:
            layer.trainable = layer.name.startswith("conv5_") and not isinstance(
                layer, tf.keras.layers.BatchNormalization
            )
    features = backbone(inputs, training=False)
    x = tf.keras.layers.AveragePooling2D(pool_size=(4, 4), name="original_avg_pool")(features)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.5, name="dropout_05")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name=f"resnet50_{preprocessing}")
    return model


def make_optimizer(name: str, learning_rate: float) -> tf.keras.optimizers.Optimizer:
    choices = {
        "adam": tf.keras.optimizers.Adam,
        "sgd": tf.keras.optimizers.SGD,
        "rmsprop": tf.keras.optimizers.RMSprop,
    }
    return choices[name](learning_rate=learning_rate)


def compile_model(model: tf.keras.Model, optimizer: str, learning_rate: float) -> None:
    model.compile(
        optimizer=make_optimizer(optimizer, learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    relevant = y_true[order].astype(np.float64)
    positives = relevant.sum()
    if positives == 0:
        return float("nan")
    precision = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
    return float((precision * relevant).sum() / positives)


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray, loss: float) -> dict:
    predictions = probabilities.argmax(axis=1)
    cm = tf.math.confusion_matrix(labels, predictions, num_classes=2).numpy().astype(int)
    defect_tp, defect_fn = int(cm[0, 0]), int(cm[0, 1])
    defect_fp, defect_tn = int(cm[1, 0]), int(cm[1, 1])
    precision = defect_tp / max(defect_tp + defect_fp, 1)
    recall = defect_tp / max(defect_tp + defect_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    total = int(cm.sum())
    accuracy = (defect_tp + defect_tn) / total
    denominator = math.sqrt(
        max((defect_tp + defect_fp) * (defect_tp + defect_fn) *
            (defect_tn + defect_fp) * (defect_tn + defect_fn), 0)
    )
    mcc = ((defect_tp * defect_tn - defect_fp * defect_fn) / denominator) if denominator else 0.0
    observed = accuracy
    expected = (
        (defect_tp + defect_fn) * (defect_tp + defect_fp)
        + (defect_fp + defect_tn) * (defect_fn + defect_tn)
    ) / (total * total)
    kappa = (observed - expected) / (1 - expected) if expected != 1 else 0.0
    auc = tf.keras.metrics.AUC(curve="ROC")
    auc.update_state((labels == 0).astype(np.int32), probabilities[:, 0])
    ap0 = average_precision((labels == 0).astype(np.int32), probabilities[:, 0])
    ap1 = average_precision((labels == 1).astype(np.int32), probabilities[:, 1])
    return {
        "n": total,
        "loss": float(loss),
        "accuracy": float(accuracy),
        "defect_precision": float(precision),
        "defect_recall": float(recall),
        "defect_f1": float(f1),
        "mcc": float(mcc),
        "kappa": float(kappa),
        "auc_roc_defect": float(auc.result().numpy()),
        "average_precision_defect": ap0,
        "average_precision_normal": ap1,
        "map": float(np.nanmean([ap0, ap1])),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    }


def environment_record(project_root: Path) -> dict:
    gpus = tf.config.list_physical_devices("GPU")
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "platform": platform.platform(),
        "gpu_devices": [gpu.name for gpu in gpus],
        "cuda_build": tf.sysconfig.get_build_info(),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
        "am3d_commit": git_head(project_root.parent / "AM3d"),
        "amdataset_commit": git_head(project_root.parent / "AMdataset"),
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

