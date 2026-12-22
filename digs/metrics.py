"""Ground-truth loading and segmentation metrics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


@dataclass
class FrameAnnotation:
    frame_idx: int
    masks: Dict[str, List[np.ndarray]]  # query -> list of [H, W] bool masks


def load_segmentation_gt(scene_path: Path) -> Tuple[List[FrameAnnotation], List[str], List[int]]:
    """Read ``segmentations/classes.txt`` and ``segmentations/<frame>/<query>.png``.

    A pixel is foreground when its alpha (RGBA), mean intensity (RGB) or value
    (L) exceeds 127.
    """
    seg_dir = Path(scene_path) / "segmentations"
    if not seg_dir.exists():
        raise FileNotFoundError(f"Segmentation directory not found: {seg_dir}")
    queries = [c.strip() for c in (seg_dir / "classes.txt").read_text().strip().split("\n")
               if c.strip()]

    annotations, frames = [], []
    for frame_dir in sorted((d for d in seg_dir.iterdir() if d.is_dir()), key=lambda d: int(d.name)):
        idx = int(frame_dir.name)
        frames.append(idx)
        masks: Dict[str, List[np.ndarray]] = {}
        for f in frame_dir.iterdir():
            if f.suffix != ".png":
                continue
            img = np.array(Image.open(f))
            if img.ndim == 3 and img.shape[2] == 4:
                m = img[:, :, 3] > 127
            elif img.ndim == 3 and img.shape[2] == 3:
                m = img.mean(axis=2) > 127
            elif img.ndim == 2:
                m = img > 127
            else:
                continue
            masks.setdefault(f.stem, []).append(m)
        annotations.append(FrameAnnotation(idx, masks))
    return annotations, queries, frames


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(gt, pred).sum() / union)


def merged_gt(masks: List[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    """Union of the GT masks of one query, resized to ``shape`` if needed."""
    out = np.zeros(shape, dtype=bool)
    for m in masks:
        if m.shape == shape:
            out |= m
        else:
            out |= np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(
                (shape[1], shape[0]), Image.NEAREST)) > 127
    return out


def evaluate_queries(annotations: List[FrameAnnotation],
                     predictions: Dict[int, Dict[str, np.ndarray]]) -> Dict:
    """mIoU and mAcc@{0.25, 0.5} averaged over all (frame, query) samples."""
    ious: Dict[str, List[float]] = {}
    for anno in annotations:
        if anno.frame_idx not in predictions:
            continue
        preds = predictions[anno.frame_idx]
        for label, gt_masks in anno.masks.items():
            if label not in preds:
                for _ in gt_masks:
                    ious.setdefault(label, []).append(0.0)
                continue
            pred = preds[label]
            ious.setdefault(label, []).append(iou(merged_gt(gt_masks, pred.shape), pred))

    all_ious = np.array([v for vs in ious.values() for v in vs])
    n = len(all_ious)
    return {
        "miou": float(all_ious.mean()) if n else 0.0,
        "macc_025": float((all_ious > 0.25).sum() / n) if n else 0.0,
        "macc_05": float((all_ious > 0.5).sum() / n) if n else 0.0,
        "miou_per_class": {k: float(np.mean(v)) for k, v in ious.items()},
        "macc_025_per_class": {k: float((np.array(v) > 0.25).sum() / len(v)) for k, v in ious.items()},
    }
