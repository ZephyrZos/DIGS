"""Association of per-frame 2D masks with the rendered instance map."""

from typing import Dict, List, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from .segmentors import InstanceMask


class BipartiteMatcher:
    """Hungarian matching between 2D masks and rendered instance regions.

    A mask inherits the global ID of its matched region when their IoU is at
    least ``iou_threshold``; otherwise it receives a new ID. Masks left out of
    the assignment inherit the ID of their best-overlapping region under the
    same threshold, so several masks may map to one instance.
    """

    def __init__(self, iou_threshold: float = 0.4):
        self.iou_threshold = iou_threshold

    def match(self, masks: List[InstanceMask], rendered_label_map: Tensor,
              lifter) -> Tuple[Tensor, Dict[int, int]]:
        """Assign a global instance ID to every mask.

        Args:
            masks: Masks of the current frame.
            rendered_label_map: [H, W] int32 instance map rendered from the
                current state (0 means unassigned).
            lifter: SemanticLifter used to allocate new IDs.

        Returns:
            global_label_map: [H, W] int32 global ID per pixel, -1 if uncovered.
            phi: Mapping from local mask ID to global instance ID.
        """
        h, w = rendered_label_map.shape
        device = rendered_label_map.device
        global_label_map = torch.full((h, w), -1, dtype=torch.int32, device=device)
        phi: Dict[int, int] = {}
        if len(masks) == 0:
            return global_label_map, phi

        rendered_unique = rendered_label_map.unique()
        rendered_ids = rendered_unique[rendered_unique > 0].cpu().tolist()

        if len(rendered_ids) == 0:
            for m in masks:
                new_id = lifter.allocate_new_id()
                phi[m.local_id] = new_id
                global_label_map[m.mask] = new_id
            return global_label_map, phi

        mask_flat = torch.stack([m.mask.reshape(-1) for m in masks]).float()
        rid = torch.tensor(rendered_ids, dtype=torch.int32, device=device)
        rendered_flat = (rendered_label_map.reshape(-1).unsqueeze(0) == rid.unsqueeze(1)).float()

        inter = mask_flat @ rendered_flat.t()
        union = mask_flat.sum(dim=1, keepdim=True) + rendered_flat.sum(dim=1, keepdim=True).t() - inter
        iou = (inter / (union + 1e-6)).cpu()

        rows, cols = linear_sum_assignment(1.0 - iou.numpy())
        assigned = set()
        for r, c in zip(rows, cols):
            m = masks[r]
            if iou[r, c].item() >= self.iou_threshold:
                gid = rendered_ids[c]
            else:
                gid = lifter.allocate_new_id()
            phi[m.local_id] = gid
            global_label_map[m.mask] = gid
            assigned.add(r)

        for i, m in enumerate(masks):
            if i in assigned:
                continue
            best_iou, best_j = iou[i].max(dim=0)
            if best_iou.item() >= self.iou_threshold:
                gid = rendered_ids[best_j.item()]
            else:
                gid = lifter.allocate_new_id()
            phi[m.local_id] = gid
            global_label_map[m.mask] = gid

        return global_label_map, phi
