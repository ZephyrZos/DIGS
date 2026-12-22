"""Instance label rendering with late argmax."""

from typing import NamedTuple

import torch
from torch import Tensor

from gaussian_renderer import render


class RenderPacket(NamedTuple):
    label_map: Tensor     # [H, W] int32 instance ID per pixel, 0 if empty
    topk_ids: Tensor      # [H, W, K] int32 front-to-back Gaussian indices, -1 if empty
    topk_weights: Tensor  # [H, W, K] float32 alpha-blending weights
    rgb: Tensor           # [3, H, W] rendered colour


def refine_boundary(label_map: Tensor, accum: Tensor, h: int, w: int,
                    confidence_threshold: float = 0.6, kernel_size: int = 5) -> Tensor:
    """Relabel low-confidence pixels with the majority label of their neighbourhood.

    The confidence of a pixel is top1 / (top1 + top2) of its accumulated votes.

    Args:
        label_map: [H*W] int32 argmax labels.
        accum: [H*W, L] accumulated votes over the L labels present in the view.
    """
    n_labels = accum.shape[1]
    if n_labels <= 1:
        return label_map.reshape(h, w).to(torch.int32)

    top_vals, _ = accum.topk(min(2, n_labels), dim=1)
    confidence = top_vals[:, 0] / top_vals.sum(dim=1).clamp(min=1e-8)
    uncertain = confidence < confidence_threshold
    if int(uncertain.sum()) == 0:
        return label_map.reshape(h, w).to(torch.int32)

    label_2d = label_map.reshape(h, w).to(torch.int32)
    uncertain_2d = uncertain.reshape(h, w)
    refined = label_2d.clone()

    present = label_2d.unique()
    present = present[present > 0]
    if len(present) == 0:
        return label_2d

    one_hot = torch.zeros(len(present), h, w, dtype=torch.float32, device=label_map.device)
    for i, lid in enumerate(present):
        one_hot[i] = (label_2d == lid).float()
    pooled = torch.nn.functional.avg_pool2d(
        one_hot.unsqueeze(0), kernel_size=kernel_size, stride=1, padding=kernel_size // 2,
    ).squeeze(0)
    neighbour_label = present[pooled.argmax(dim=0)]
    refined[uncertain_2d] = neighbour_label[uncertain_2d]
    return refined


def late_argmax(topk_ids: Tensor, topk_weights: Tensor, sem_label_ids: Tensor,
                sem_label_probs: Tensor, boundary_refine: bool = False,
                boundary_confidence: float = 0.6, boundary_kernel: int = 5) -> Tensor:
    """Pixel-level argmax over the blended top-M label distributions.

    Every contributing Gaussian casts weight * pi_m for each of its M labels and
    the label with the largest accumulated vote wins the pixel.

    Returns:
        [H, W] int32 instance map, 0 where nothing was voted.
    """
    h, w, k = topk_ids.shape
    device = topk_ids.device
    n_pix = h * w

    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    valid = (flat_ids >= 0) & (flat_w > 0)
    if not valid.any():
        return torch.zeros(h, w, dtype=torch.int32, device=device)

    valid_idx = valid.nonzero(as_tuple=True)[0]
    gids = flat_ids[valid_idx].long()
    weight = flat_w[valid_idx]
    pixel = (valid_idx // k).long()

    labels = sem_label_ids[gids]
    probs = sem_label_probs[gids]
    pixel = pixel.unsqueeze(1).expand_as(labels).reshape(-1)
    labels = labels.reshape(-1)
    votes = (weight.unsqueeze(1) * probs).reshape(-1)

    keep = (labels > 0) & (votes > 1e-6)
    if not keep.any():
        return torch.zeros(h, w, dtype=torch.int32, device=device)
    labels, votes, pixel = labels[keep], votes[keep], pixel[keep]

    unique_labels = labels.unique()
    n_labels = len(unique_labels)
    to_compact = torch.zeros(int(unique_labels.max()) + 1, dtype=torch.long, device=device)
    to_compact[unique_labels.long()] = torch.arange(n_labels, device=device)

    accum = torch.zeros(n_pix * n_labels, dtype=torch.float32, device=device)
    accum.scatter_add_(0, (pixel * n_labels + to_compact[labels.long()]).long(), votes)
    accum = accum.reshape(n_pix, n_labels)

    result = unique_labels[accum.argmax(dim=1)]
    result[accum.sum(dim=1) == 0] = 0

    if boundary_refine:
        return refine_boundary(result, accum, h, w, boundary_confidence, boundary_kernel)
    return result.reshape(h, w).to(torch.int32)


def render_labels(camera, gaussians, pipe, bg_color: Tensor, sem_label_ids: Tensor,
                  sem_label_probs: Tensor, kernel_size: float = 0.1,
                  boundary_refine: bool = False, boundary_confidence: float = 0.6,
                  boundary_kernel: int = 5) -> RenderPacket:
    """Rasterise the scene once and resolve the instance map with late argmax."""
    with torch.no_grad():
        pkg = render(camera, gaussians, pipe, bg_color, kernel_size=kernel_size)
    label_map = late_argmax(
        pkg["topk_gaussian_ids"], pkg["topk_weights"], sem_label_ids, sem_label_probs,
        boundary_refine=boundary_refine, boundary_confidence=boundary_confidence,
        boundary_kernel=boundary_kernel,
    )
    return RenderPacket(label_map, pkg["topk_gaussian_ids"], pkg["topk_weights"], pkg["render"])
