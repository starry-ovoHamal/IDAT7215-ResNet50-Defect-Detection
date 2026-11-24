# Dependencies

## Direct Python dependencies

| Package | Pinned version | Purpose |
|---|---:|---|
| TensorFlow | 2.21.0 | model, data pipeline, training, evaluation |
| NumPy | 2.4.6 | numerical summaries and verification |
| h5py | 3.14.0 | checkpoint tensor equality audit |
| Matplotlib | 3.11.2 | result figures |

Python is constrained to `>=3.11,<3.12`; the completed environment used
3.11.18. Keras 3.15.1 was supplied by TensorFlow.

For GPU use, install TensorFlow's CUDA extra or otherwise provide compatible
NVIDIA runtime libraries. `scripts/run_gpu.sh` expects the pip-installed
NVIDIA libraries under the selected environment's `site-packages/nvidia`
directory. The completed environment reported CUDA 12.5.1 and cuDNN 9 through
TensorFlow's build information.

## External tools

- `uv` for environment management
- Git for recording source/dataset commit IDs
- tmux is optional and used only for background pipeline management
- WSL2/Linux shell tools (`bash`, `find`, `sort`, `tee`)

No dependency installer is invoked automatically by any training script.

