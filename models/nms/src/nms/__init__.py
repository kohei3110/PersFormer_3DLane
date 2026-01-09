from __future__ import annotations

import warnings
from typing import Tuple

import torch


# Try to import the compiled CUDA extension. If it isn't available (common on newer
# distros / mismatched CUDA toolchains), fall back to a pure PyTorch implementation.
try:
    from . import details  # type: ignore
    _HAS_EXT = True
except Exception as e:  # noqa: BLE001
    details = None  # type: ignore
    _HAS_EXT = False
    _IMPORT_ERR = e


# Must match constants in src/nms_kernel.cu
_N_OFFSETS = 72
_N_STRIPS = _N_OFFSETS - 1
_PROP_SIZE = 5 + _N_OFFSETS
_DATASET_OFFSET = 0


def _round_int(x: float) -> int:
    # Kernel uses a "0.5 rounding trick"; emulate reasonably.
    return int(x + 0.5) if x >= 0 else int(x - 0.5)


def _lane_overlap(a: torch.Tensor, b: torch.Tensor, threshold: float) -> bool:
    """Fallback of CUDA devIoU() in nms_kernel.cu.

    Returns True if the distance over the overlap region is below threshold.
    """
    start_a = _round_int(float(a[2]) * _N_STRIPS - _DATASET_OFFSET)
    start_b = _round_int(float(b[2]) * _N_STRIPS - _DATASET_OFFSET)
    start = max(start_a, start_b)

    la = float(a[4]) - 1.0
    lb = float(b[4]) - 1.0
    end_a = start_a + int(la + 0.5) - (1 if la < 0 else 0)
    end_b = start_b + int(lb + 0.5) - (1 if lb < 0 else 0)
    end = min(min(end_a, end_b), _N_OFFSETS - 1)

    if end < start:
        return False

    sa = 5 + start
    sb = 5 + end + 1  # exclusive
    dist = (a[sa:sb] - b[sa:sb]).abs().sum()
    return bool(dist < (threshold * (end - start + 1)))


def _nms_forward_fallback(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    overlap: float,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch fallback matching details.nms_forward signature.

    Returns:
      - keep: LongTensor [N] kept original indices (padded with zeros)
      - num_to_keep: scalar LongTensor
      - parent_object_index: LongTensor [N] where 1..K indicates the kept lane id
    """
    if boxes.ndim != 2 or int(boxes.size(1)) != _PROP_SIZE:
        raise ValueError(f"Expected boxes shape [N, {_PROP_SIZE}], got {tuple(boxes.shape)}")
    if scores.ndim != 1 or int(scores.numel()) != int(boxes.size(0)):
        raise ValueError(
            f"Expected scores shape [N] matching boxes. Got {tuple(scores.shape)} vs N={int(boxes.size(0))}"
        )

    device = boxes.device
    n = int(boxes.size(0))
    top_k = int(top_k)

    if n == 0:
        keep = torch.zeros((0,), dtype=torch.long, device=device)
        num_to_keep = torch.zeros((), dtype=torch.long, device=device)
        parent = torch.zeros((0,), dtype=torch.long, device=device)
        return keep, num_to_keep, parent

    idx = torch.argsort(scores, descending=True)

    keep = torch.zeros((n,), dtype=torch.long, device=device)
    parent = torch.zeros((n,), dtype=torch.long, device=device)

    suppressed = [False] * n
    num_kept = 0

    for i in range(n):
        if suppressed[i]:
            continue

        idx_i = int(idx[i].item())
        keep[num_kept] = idx_i
        parent[idx_i] = num_kept + 1

        a = boxes[idx_i]
        for j in range(i + 1, n):
            if suppressed[j]:
                continue
            idx_j = int(idx[j].item())
            b = boxes[idx_j]
            if _lane_overlap(a, b, float(overlap)):
                suppressed[j] = True
                parent[idx_j] = num_kept + 1

        num_kept += 1
        if num_kept == top_k:
            break

    num_to_keep = torch.tensor(min(top_k, num_kept), dtype=torch.long, device=device)
    return keep, num_to_keep, parent


def nms(boxes, scores, overlap, top_k):
    """Public API: from nms import nms"""
    if _HAS_EXT:
        return details.nms_forward(boxes, scores, overlap, top_k)  # type: ignore[attr-defined]

    warnings.warn(
        f"[nms] CUDA extension 'nms.details' is not available; using slow fallback. Original error: {_IMPORT_ERR}",
        RuntimeWarning,
    )
    return _nms_forward_fallback(boxes, scores, overlap, top_k)
