# ==============================================================================
# Binaries and/or source for the following packages or projects are presented under one or more of the following open
# source licenses:
# setup.py       The PersFormer Authors        Apache License, Version 2.0
#
# Contact simachonghao@pjlab.org.cn if you have any issue
#
# See:
# https://github.com/lucastabelini/LaneATT/tree/main/lib/nms/setup.py
#
# Copyright (c) 2022 The PersFormer Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import os
from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


def _truthy(v: str) -> bool:
    return v not in ("", "0", "false", "False", "no", "No")


def _has_nvcc() -> bool:
    """Return True if a usable nvcc is discoverable via CUDA_HOME."""
    if not CUDA_HOME:
        return False
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    return os.path.isfile(nvcc) and os.access(nvcc, os.X_OK)


# Default: DO NOT build the CUDA extension (so users on modern OS/toolchains can still run).
# Opt-in via env var:
#   NMS_BUILD_CUDA=1  (or FORCE_CUDA=1)
_ENABLE_CUDA = _truthy(os.environ.get("NMS_BUILD_CUDA", "0")) or _truthy(os.environ.get("FORCE_CUDA", "0"))
_DISABLE_CUDA = _truthy(os.environ.get("NMS_DISABLE_CUDA", "0"))

ext_modules = []
cmdclass = {}

if _ENABLE_CUDA and (not _DISABLE_CUDA) and _has_nvcc():
    ext_modules = [CUDAExtension("nms.details", ["src/nms.cpp", "src/nms_kernel.cu"])]
    cmdclass = {"build_ext": BuildExtension}
else:
    reasons = []
    if not _ENABLE_CUDA:
        reasons.append("CUDA build disabled by default (set NMS_BUILD_CUDA=1 to enable)")
    if _DISABLE_CUDA:
        reasons.append("NMS_DISABLE_CUDA is set")
    if _ENABLE_CUDA and not _has_nvcc():
        reasons.append("nvcc not found via CUDA_HOME")
    print(f"[nms] Installing without CUDA extension: {', '.join(reasons) or 'unknown reason'}")

setup(
    name="nms",
    packages=["nms"],
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)