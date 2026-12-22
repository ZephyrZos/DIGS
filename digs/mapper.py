"""Class-agnostic ontology mapping over a sequence of posed frames."""

from typing import Dict

import torch
from torch import Tensor

from .lifter import SemanticLifter
from .matcher import BipartiteMatcher
from .renderer import render_labels
from .segmentors import frame_index


class SemanticMapper:
    """Per-frame render, associate, decay and vote loop on a frozen 3DGS scene.

    Args:
        gaussians: GaussianModel whose geometry stays fixed.
        segmentor: Object with ``segment(image, frame_idx) -> List[InstanceMask]``.
        k_init: Initial size of the instance ID registry.
        iou_threshold: IoU required to inherit an existing instance ID.
        tau: Dirichlet prior strength.
        decay: Evidence decay applied to visible Gaussians before each vote.
        decay_min_weight: A Gaussian counts as visible when its total blending
            weight in the frame exceeds this value.
        top_m: Size of the per-Gaussian label distribution.
    """

    def __init__(self, gaussians, segmentor, k_init: int = 256, iou_threshold: float = 0.4,
                 tau: float = 5.0, decay: float = 0.95, decay_min_weight: float = 0.5,
                 top_m: int = 3, device: str = "cuda"):
        self.gaussians = gaussians
        self.segmentor = segmentor
        self.lifter = SemanticLifter(gaussians.get_xyz.shape[0], k_init=k_init, tau=tau,
                                     top_m=top_m, device=device)
        self.matcher = BipartiteMatcher(iou_threshold=iou_threshold)
        self.decay = decay
        self.decay_min_weight = decay_min_weight
        self.device = device

    def step(self, camera, pipe, bg_color: Tensor) -> Dict[int, int]:
        """Map one frame and return its mask-to-instance assignment (local ID -> global ID)."""
        lifter = self.lifter
        pkt = render_labels(camera, self.gaussians, pipe, bg_color,
                            lifter.sem_label_ids, lifter.sem_label_probs)

        masks = self.segmentor.segment(camera.original_image, frame_index(camera.image_name))

        prev_max_id = lifter.max_global_id
        global_label_map, phi = self.matcher.match(masks, pkt.label_map, lifter)

        matched_old = {gid for gid in phi.values() if gid <= prev_max_id}
        visible = set(pkt.label_map.unique().cpu().tolist())
        visible.discard(0)
        visible.discard(-1)
        lifter.update_stability(matched_old, visible)

        n = lifter.num_gaussians
        flat_ids = pkt.topk_ids.reshape(-1)
        flat_w = pkt.topk_weights.reshape(-1)
        valid = (flat_ids >= 0) & (flat_ids < n)
        total_w = torch.zeros(n, dtype=torch.float32, device=self.device)
        total_w.scatter_add_(0, flat_ids[valid].long(), flat_w[valid])
        lifter.decay(self.decay, total_w > self.decay_min_weight)

        lifter.scatter_vote(pkt.topk_ids, pkt.topk_weights, global_label_map)
        lifter.refresh()
        return phi

    def run(self, cameras, pipe, bg_color: Tensor, progress: bool = True) -> None:
        """Map the frames once, in the given order."""
        from tqdm import tqdm
        for cam in (tqdm(cameras, desc="Mapping") if progress else cameras):
            self.step(cam, pipe, bg_color)

    # Convenience accessors -------------------------------------------------

    @property
    def instance_ids(self) -> Tensor:
        return self.lifter.instance_ids

    def labels(self, camera, pipe, bg_color: Tensor, **kwargs):
        """Render the instance map of ``camera`` from the current state."""
        return render_labels(camera, self.gaussians, pipe, bg_color,
                             self.lifter.sem_label_ids, self.lifter.sem_label_probs, **kwargs)
