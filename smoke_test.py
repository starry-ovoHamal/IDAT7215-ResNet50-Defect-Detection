from pathlib import Path

import tensorflow as tf

from resnet50_repro.core import (
    build_model,
    compile_model,
    configure_seed,
    load_manifest,
    make_dataset,
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "AMdataset" / "dataset"
samples = load_manifest(ROOT / "data" / "study_one_split.csv", DATASET)
configure_seed(42)
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise SystemExit("Smoke test requires a TensorFlow GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

train = [row for row in samples if row.split == "train"]
batch = next(iter(make_dataset(train, DATASET, 2, "divide_255", False, 42)))
model = build_model("divide_255")
compile_model(model, "adam", 0.001)
before = [weight.numpy().copy() for weight in model.get_layer("dense_64").weights]
result = model.train_on_batch(*batch, return_dict=True)
after = [weight.numpy() for weight in model.get_layer("dense_64").weights]
changed = any(not (left == right).all() for left, right in zip(before, after))
backbone = model.get_layer("resnet50")
print({
    "status": "OK",
    "batch_shape": batch[0].shape.as_list(),
    "labels": batch[1].numpy().tolist(),
    "metrics": {key: float(value) for key, value in result.items()},
    "gpu": gpus[0].name,
    "backbone_trainable": backbone.trainable,
    "trainable_head_updated": changed,
})
if backbone.trainable or not changed:
    raise SystemExit("Frozen-backbone smoke test invariant failed")

