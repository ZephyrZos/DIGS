"""Steps shared by the evaluation scripts: scene loading, mapping, filtering and view selection."""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from gaussian_renderer import render
from scene import Scene
from scene.gaussian_model import GaussianModel

from .mapper import SemanticMapper
from .segmentors import frame_index

PIPE = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)


def load_scene(source_path: str, model_path: str, load_iteration: int = -1,
               images: str = "images", kernel_size: float = 0.1):
    """Load a trained Mip-Splatting model together with its train and test cameras."""
    model_args = argparse.Namespace(
        source_path=os.path.abspath(source_path), model_path=model_path, images=images,
        resolution=-1, white_background=False, data_device="cuda", eval=True,
        kernel_size=kernel_size, ray_jitter=False, resample_gt_image=False,
        load_allres=False, sample_more_highres=False, sh_degree=3,
    )
    gaussians = GaussianModel(sh_degree=3)
    scene = Scene(model_args, gaussians, load_iteration=load_iteration, shuffle=False)
    return gaussians, scene


def cameras_by_index(cameras) -> Dict[int, object]:
    """Map trailing frame numbers to cameras, skipping held-out ``test_*`` views."""
    out = {}
    for cam in cameras:
        if cam.image_name.startswith("test_"):
            continue
        idx = frame_index(cam.image_name)
        if idx is not None:
            out[idx] = cam
    return out


def mapping_cameras(cameras) -> List[object]:
    """Non-test cameras in increasing frame order."""
    by_idx = cameras_by_index(cameras)
    return [by_idx[i] for i in sorted(by_idx)]


def run_mapping(gaussians, segmentor, cameras, k_init: int,
                iou_threshold: float, tau: float = 5.0, decay: float = 0.95,
                top_m: int = 3) -> SemanticMapper:
    mapper = SemanticMapper(gaussians, segmentor, k_init=k_init, iou_threshold=iou_threshold,
                            tau=tau, decay=decay, top_m=top_m)
    bg = torch.zeros(3, device="cuda")
    mapper.run(cameras, PIPE, bg)
    return mapper


def stability_filter(mapper: SemanticMapper, match_min: int = 30, miss_max: int = 30,
                     min_instances: int = 30) -> Dict[str, int]:
    """Drop instances that were rarely matched or are frequently missed.

    An instance passes when match_count > match_min and miss_count < miss_max.
    If fewer than ``min_instances`` pass, instances with miss_count < miss_max
    are added back in order of decreasing match_count. Removed instances are
    cleared from the hard labels, which define the query candidates; the top-M
    distributions used for rendering are left unchanged.
    """
    lifter = mapper.lifter
    instance_ids = lifter.instance_ids
    ids = [i for i in instance_ids.unique().cpu().tolist() if i > 0]

    records = []
    for inst_id in ids:
        mc, miss = lifter.stability(inst_id)
        records.append((inst_id, mc, miss, mc > match_min and miss < miss_max))
    records.sort(key=lambda x: -x[1])

    kept = {r[0] for r in records if r[3]}
    n_passed = len(kept)
    if len(kept) < min_instances:
        for inst_id, mc, miss, _ in records:
            if inst_id not in kept and miss < miss_max:
                kept.add(inst_id)
            if len(kept) >= min_instances:
                break

    for inst_id, _, _, _ in records:
        if inst_id not in kept:
            sel = instance_ids == inst_id
            if sel.sum() > 0:
                instance_ids[sel] = 0
    n_kept = int((instance_ids.unique() > 0).sum())
    return {"discovered": lifter.max_global_id, "active": len(ids), "passed": n_passed,
            "kept": n_kept}


def ranked_instances(mapper: SemanticMapper) -> List[Tuple[int, int, int]]:
    """(instance_id, match_count, miss_count) of surviving instances, most matched first."""
    out = []
    for iid in mapper.instance_ids.unique().cpu().tolist():
        if iid <= 0:
            continue
        mc, miss = mapper.lifter.stability(iid)
        out.append((iid, mc, miss))
    out.sort(key=lambda x: -x[1])
    return out


def views_by_area(mapper: SemanticMapper, cameras, instance_ids: List[int]) -> Dict[int, list]:
    """For each instance, the cameras in which it is visible, sorted by rendered area."""
    bg = torch.zeros(3, device="cuda")
    wanted = set(instance_ids)
    views = {iid: [] for iid in instance_ids}
    for cam in tqdm(cameras, desc="View selection"):
        lm = mapper.labels(cam, PIPE, bg).label_map.cpu().numpy()
        for uid in np.unique(lm):
            if uid <= 0 or uid not in wanted:
                continue
            area = int((lm == uid).sum())
            if area > 0:
                views[uid].append((area, cam))
    for iid in views:
        views[iid].sort(key=lambda x: -x[0])
    return views


def extract_subset(gaussians: GaussianModel, mask: torch.Tensor,
                   outlier_sigma: float = 2.0) -> GaussianModel:
    """Copy the selected Gaussians into a new model for isolated rendering.

    Low-opacity floaters (opacity < 0.5) farther than mean + outlier_sigma * std
    from the opacity-weighted centroid are dropped.
    """
    xyz = gaussians._xyz[mask].detach()
    if xyz.shape[0] > 10:
        opacity = torch.sigmoid(gaussians._opacity[mask].detach().squeeze(-1))
        weights = opacity / (opacity.sum() + 1e-8)
        centroid = (xyz * weights.unsqueeze(1)).sum(dim=0)
        dists = (xyz - centroid).norm(dim=1)
        dist_mean = (dists * weights).sum()
        dist_std = (weights * (dists - dist_mean) ** 2).sum().sqrt().clamp(min=1e-4)
        inlier = (dists < dist_mean + outlier_sigma * dist_std) | (opacity > 0.5)
        if inlier.sum() > 0 and inlier.sum() < xyz.shape[0]:
            sub_mask = mask.clone()
            sub_mask[mask.nonzero(as_tuple=True)[0][~inlier]] = False
            mask = sub_mask

    sub = GaussianModel(gaussians.max_sh_degree)
    sub._xyz = gaussians._xyz[mask].detach()
    sub._features_dc = gaussians._features_dc[mask].detach()
    sub._features_rest = gaussians._features_rest[mask].detach()
    sub._scaling = gaussians._scaling[mask].detach()
    sub._rotation = gaussians._rotation[mask].detach()
    sub._opacity = gaussians._opacity[mask].detach()
    sub.active_sh_degree = gaussians.active_sh_degree
    sub.filter_3D = gaussians.filter_3D[mask].detach()
    return sub


def render_rgb(camera, gaussians, kernel_size: float = 0.1) -> torch.Tensor:
    """[3, H, W] colour render clamped to [0, 1], on the CPU."""
    bg = torch.zeros(3, device="cuda")
    with torch.no_grad():
        out = render(camera, gaussians, PIPE, bg, kernel_size=kernel_size)
    return out["render"].clamp(0, 1).cpu()


def padded_box(mask: np.ndarray, padding: float, h: int, w: int) -> Tuple[int, int, int, int]:
    """Bounding box (y1, y2, x1, x2) of a mask, enlarged by ``padding`` times its longer side."""
    ys, xs = np.where(mask)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    pad = int(max(y2 - y1, x2 - x1) * padding)
    return max(0, y1 - pad), min(h, y2 + pad), max(0, x1 - pad), min(w, x2 + pad)
