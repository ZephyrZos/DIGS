"""Loaders for per-frame class-agnostic 2D masks."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor


@dataclass
class InstanceMask:
    mask: Tensor   # [H, W] bool
    local_id: int  # index within the frame
    area: int


def _index_npz(directory: Path) -> Dict[int, Path]:
    index = {}
    for path in sorted(directory.glob("*.npz")):
        m = re.search(r"(\d+)", path.stem)
        if m:
            index[int(m.group(1))] = path
    return index


class LabelMapSegmentor:
    """Reads ``<dir>/<frame>.npz`` files written by ``extract_sam_masks.py``.

    Each file holds one [H, W] int32 label map (key ``default``, -1 marks
    uncovered pixels). Label maps are resized with nearest-neighbour
    interpolation to the render resolution when needed, and masks with fewer
    than ``min_area`` pixels are dropped.
    """

    def __init__(self, mask_dir: str, min_area: int = 0, device: str = "cuda"):
        self.mask_dir = Path(mask_dir)
        self.min_area = min_area
        self.device = device
        self._index = _index_npz(self.mask_dir)
        self._cache: Dict[int, List[InstanceMask]] = {}
        if not self._index:
            raise FileNotFoundError(f"No mask files found in {self.mask_dir}")

    def segment(self, image: Tensor, frame_idx: int) -> List[InstanceMask]:
        if frame_idx in self._cache:
            return self._cache[frame_idx]
        if frame_idx not in self._index:
            raise FileNotFoundError(f"No masks for frame {frame_idx} in {self.mask_dir}")

        label_map = np.load(str(self._index[frame_idx]))["default"]
        target_h, target_w = int(image.shape[-2]), int(image.shape[-1])
        if label_map.shape != (target_h, target_w):
            import cv2
            label_map = cv2.resize(label_map, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        ids = np.unique(label_map)
        result = []
        for uid in ids[ids >= 0]:
            mask = label_map == uid
            area = int(mask.sum())
            if area < self.min_area:
                continue
            result.append(InstanceMask(mask=torch.from_numpy(mask).to(self.device),
                                       local_id=len(result), area=area))
        self._cache[frame_idx] = result
        return result


class PngLabelSegmentor:
    """Reads uint8 label maps ``<dir>/frame<idx:06d>.png`` (0 is background)."""

    def __init__(self, cache_dir: str, min_area: int = 100, device: str = "cuda"):
        self.cache_dir = Path(cache_dir)
        self.min_area = min_area
        self.device = device
        self._cache: Dict[int, np.ndarray] = {}

    def _load(self, frame_idx: int) -> np.ndarray:
        if frame_idx not in self._cache:
            label = np.array(Image.open(self.cache_dir / f"frame{frame_idx:06d}.png"))
            if label.ndim == 3:
                label = label[..., 0]
            self._cache[frame_idx] = label.astype(np.uint8)
        return self._cache[frame_idx]

    def segment(self, image: Tensor, frame_idx: int) -> List[InstanceMask]:
        label = self._load(frame_idx)
        h, w = label.shape
        target_h, target_w = image.shape[1], image.shape[2]
        if (h, w) != (target_h, target_w):
            t = torch.from_numpy(label)[None, None].float()
            t = torch.nn.functional.interpolate(t, size=(target_h, target_w), mode="nearest")
            label = t[0, 0].numpy().astype(np.int32)
        else:
            label = label.astype(np.int32)

        masks = []
        for local_id in np.unique(label):
            if local_id <= 0:
                continue
            binary = label == local_id
            area = int(binary.sum())
            if area < self.min_area:
                continue
            masks.append(InstanceMask(mask=torch.from_numpy(binary).to(self.device),
                                      local_id=int(local_id), area=area))
        masks.sort(key=lambda m: m.area, reverse=True)
        for i, m in enumerate(masks):
            m.local_id = i
        return masks


class ClassLabelSegmentor:
    """One mask per class of the ground-truth maps ``<dir>/semantic_class_<idx>.png``.

    ``local_id`` is the class ID (0 is background), so the assignment returned
    by the mapper gives the class of every instance matched in a frame.
    """

    def __init__(self, label_dir: str, min_area: int = 100, device: str = "cuda"):
        self.label_dir = Path(label_dir)
        self.min_area = min_area
        self.device = device

    def segment(self, image: Tensor, frame_idx: int) -> List[InstanceMask]:
        label = np.array(Image.open(self.label_dir / f"semantic_class_{frame_idx}.png"))
        if label.ndim == 3:
            label = label[..., 0]
        label = label.astype(np.int32)
        target_h, target_w = image.shape[1], image.shape[2]
        if label.shape != (target_h, target_w):
            t = torch.from_numpy(label)[None, None].float()
            t = torch.nn.functional.interpolate(t, size=(target_h, target_w), mode="nearest")
            label = t[0, 0].numpy().astype(np.int32)

        masks = []
        for class_id in np.unique(label):
            if class_id <= 0:
                continue
            binary = label == class_id
            area = int(binary.sum())
            if area < self.min_area:
                continue
            masks.append(InstanceMask(mask=torch.from_numpy(binary).to(self.device),
                                      local_id=int(class_id), area=area))
        masks.sort(key=lambda m: m.area, reverse=True)
        return masks


def frame_index(image_name: str) -> Optional[int]:
    """Trailing integer of an image name ("frame_00041" -> 41, "00" -> 0)."""
    if image_name.isdigit():
        return int(image_name)
    m = re.search(r"(\d+)$", image_name)
    return int(m.group(1)) if m else None
