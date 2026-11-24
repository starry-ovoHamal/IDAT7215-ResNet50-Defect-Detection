import json

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise SystemExit("No TensorFlow GPU device detected")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

with tf.device("/GPU:0"):
    left = tf.random.uniform((2048, 2048), seed=42)
    right = tf.random.uniform((2048, 2048), seed=43)
    result = tf.linalg.matmul(left, right)
    checksum = float(tf.reduce_sum(result).numpy())

logical = tf.config.list_logical_devices("GPU")
details = tf.config.experimental.get_device_details(gpus[0])
print(json.dumps({
    "tensorflow": tf.__version__,
    "physical_gpus": [gpu.name for gpu in gpus],
    "logical_gpus": [gpu.name for gpu in logical],
    "device_details": details,
    "matmul_device": result.device,
    "matmul_shape": result.shape.as_list(),
    "checksum": checksum,
}, indent=2, default=str))
if "GPU:0" not in result.device:
    raise SystemExit(f"Matrix multiplication was not placed on GPU: {result.device}")

