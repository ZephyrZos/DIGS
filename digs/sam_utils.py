"""Post-processing of SAM automatic masks."""

from typing import Any, Dict, List

import numpy as np


def to_label_map(masks: List[Dict[str, Any]], shape) -> np.ndarray:
    """Paint masks in ascending score order (later masks win) into an int32 map, -1 = empty.

    Labels are made contiguous in painting order.
    """
    masks = sorted(masks, key=lambda m: m["predicted_iou"] * m["stability_score"])
    label = -np.ones(shape, dtype=np.int32)
    for i, m in enumerate(masks):
        label[m["segmentation"]] = i
    ids = np.unique(label)
    for i, j in enumerate(ids[ids >= 0]):
        label[label == j] = i
    return label
