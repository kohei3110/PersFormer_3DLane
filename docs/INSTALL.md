# Installation

This document provides setup instructions.

## Environment setup

We develop with PyTorch 1.8, and higher versions may work. Versions lower than (but not included) PyTorch 1.7 are not supported because we use some DDP functions like `all_reduce()` / `all_gather()`.

```bash
git clone https://github.com/OpenPerceptionX/PersFormer_3DLane.git
cd PersFormer_3DLane/

conda create -n lanemd_torch18 python=3.8 -y
conda activate lanemd_torch18

# PyTorch (example: CUDA 11.1 build)
pip3 install torch==1.8.1+cu111 torchvision==0.9.1+cu111 \
    -f https://download.pytorch.org/whl/torch_stable.html

# Alternative (example: CUDA 10.1)
# conda install pytorch==1.8.0 torchvision==0.9.0 torchaudio==0.8.0 cudatoolkit=10.1 -c pytorch

pip3 install -r requirements.txt
```

## Quick start (no custom CUDA ops)

If you just want to run training/inference quickly (especially on newer OS/toolchains where compiling custom CUDA extensions is painful), you can skip building the custom CUDA ops.

This repository supports a slow fallback path:

- `models/nms`: installs as a pure-Python package by default (no `nvcc` required)
- `models/ops`: MultiScaleDeformableAttention falls back to a PyTorch reference implementation

```bash
cd models/nms/
python -m pip install -v .

# Do NOT build custom ops for the slow fallback path:
# cd ../ops/
# bash make.sh
```

## Optional: build custom CUDA ops (faster)

If you want maximum speed, you can compile the custom CUDA extensions. This requires a compatible CUDA Toolkit (`nvcc`) and a compatible C++ toolchain.

```bash
# (Optional) faster builds for PyTorch extensions
# pip install ninja

cd models/ops/
bash make.sh

cd ../nms/
NMS_BUILD_CUDA=1 python -m pip install -v .
```

## Notes / troubleshooting

- If you see an error about `nvcc` when installing `models/nms`, make sure you did not set `NMS_BUILD_CUDA=1` (CUDA build is opt-in).
- If you compile custom ops and see CUDA path / architecture issues, set `CUDA_HOME` to your CUDA Toolkit root (example for CUDA 11.4):

    ```bash
    export CUDA_HOME=/usr/local/cuda-11.4
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    ```