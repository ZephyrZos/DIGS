"""Replica evaluation under the class-agnostic instance protocol of Gaga.

Masks of the training views come from SAM ViT-H with the configuration and
post-processing of Gaga. They are cached as PNG label maps and generated on the
first run. Predicted instance maps of the test views are matched to the ground
truth instances with the Hungarian algorithm over IoU averaged across views,
and mean IoU, Precision@0.5 and Recall@0.5 are reported.

Example:
    python eval_replica.py -s data/replica/office_0 -m output/replica/office_0 \
        --output_dir results/replica
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from digs.pipeline import PIPE, run_mapping
from digs.segmentors import PngLabelSegmentor, frame_index
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import cameraList_from_camInfos


class GagaSAM:
    """SAM automatic masks merged into one label map as in Gaga.

    Masks with predicted IoU below ``confidence_threshold`` are dropped, the
    rest are painted in increasing score order, and a mask is kept only if more
    than 10% of it remains visible.
    """

    def __init__(self, checkpoint: str, points_per_side: int = 64, points_per_batch: int = 64,
                 pred_iou_thresh: float = 0.7, confidence_threshold: float = 0.5,
                 device: str = "cuda"):
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        sam = sam_model_registry["vit_h"](checkpoint=checkpoint).to(device).eval()
        self.generator = SamAutomaticMaskGenerator(
            model=sam, points_per_side=points_per_side, points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou_thresh, output_mode="binary_mask")
        self.confidence_threshold = confidence_threshold

    def label_map(self, image: torch.Tensor) -> np.ndarray:
        h, w = image.shape[1], image.shape[2]
        rgb = (image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
        records = self.generator.generate(rgb)
        if not records:
            return np.zeros((h, w), dtype=np.uint8)
        masks = torch.from_numpy(np.stack([r["segmentation"] for r in records])).float()
        scores = torch.from_numpy(np.array([r["predicted_iou"] for r in records], dtype=np.float32))

        keep = scores >= self.confidence_threshold
        if keep.sum() == 0:
            return np.zeros((h, w), dtype=np.uint8)
        masks, scores = masks[keep], scores[keep]
        if masks.shape[0] > 255:
            top = torch.topk(scores, k=255).indices
            masks, scores = masks[top], scores[top]

        _, order = torch.sort(scores)
        painted = np.zeros((h, w), dtype=np.uint8)
        for idx in (order + 1).tolist():
            painted[(masks[idx - 1] == 1).cpu().numpy()] = int(idx)

        out = np.zeros((h, w), dtype=np.uint8)
        cur = 1
        for idx in np.unique(painted):
            if idx == 0:
                continue
            visible = painted == idx
            full = masks[int(idx) - 1].bool().cpu().numpy()
            if visible.sum() > 0 and full.sum() > 0 and visible.sum() / full.sum() > 0.1:
                out[visible] = cur
                cur += 1
        return out


def gaga_metric(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """Hungarian matching on per-pair IoU averaged over the views where the GT instance appears."""
    gt_ids, pred_ids = torch.unique(gt), torch.unique(pred)
    n_gt, n_pred = int(gt_ids.numel()), int(pred_ids.numel())
    iou = torch.zeros((n_gt, max(n_gt, n_pred)), device=gt.device, dtype=torch.float32)
    for i in tqdm(range(n_gt), desc="IoU matrix"):
        g = gt == gt_ids[i]
        present = g.view(g.shape[0], -1).any(dim=1)
        if present.sum() == 0:
            continue
        g = g[present]
        for j in range(n_pred):
            p = pred[present] == pred_ids[j]
            inter = torch.logical_and(p, g).view(g.shape[0], -1).sum(dim=1).float()
            union = torch.logical_or(p, g).view(g.shape[0], -1).sum(dim=1).float()
            iou[i, j] = (inter / union).mean()

    rows, cols = linear_sum_assignment(iou.cpu().numpy(), maximize=True)
    paired = iou[rows, cols]
    hits = int((paired > 0.5).sum().item())
    return {"mean_iou": float(paired.mean().item()) if paired.numel() else float("nan"),
            "precision_05": hits / max(n_pred, 1), "recall_05": hits / max(n_gt, 1),
            "num_gt": n_gt, "num_pred": n_pred, "num_hit_05": hits}


def drop_small_instances(lifter, min_gaussians: int) -> int:
    """Remove instances held by fewer than ``min_gaussians`` Gaussians from all labels."""
    ids, counts = torch.unique(lifter.instance_ids, return_counts=True)
    dropped = ids[(ids > 0) & (counts < min_gaussians)]
    if len(dropped) > 0:
        lifter.instance_ids[torch.isin(lifter.instance_ids, dropped)] = 0
        sel = torch.isin(lifter.sem_label_ids, dropped)
        lifter.sem_label_ids[sel] = 0
        lifter.sem_label_probs[sel] = 0.0
    return len(dropped)


def main(args):
    torch.set_grad_enabled(False)
    src = Path(args.source_path)
    scene_name = src.name
    out_dir = Path(args.output_dir) / scene_name
    out_dir.mkdir(parents=True, exist_ok=True)

    info = readColmapSceneInfo(path=str(src), images="images", eval=True)
    cam_args = Namespace(resolution=-1, data_device="cuda")
    train_cams = sorted(cameraList_from_camInfos(info.train_cameras, 1.0, cam_args),
                        key=lambda c: c.image_name)
    test_cams = sorted(cameraList_from_camInfos(info.test_cameras, 1.0, cam_args),
                       key=lambda c: c.image_name)

    gaussians = GaussianModel(sh_degree=3)
    ply = Path(args.model_path) / f"point_cloud/iteration_{args.load_iteration}/point_cloud.ply"
    gaussians.load_ply(str(ply))

    # SAM masks of the training views, generated once and cached as PNG label maps.
    mask_dir = Path(args.mask_dir or src / "sam_masks")
    mask_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in train_cams if not (mask_dir / f"frame{frame_index(c.image_name):06d}.png").exists()]
    if missing:
        sam = GagaSAM(args.sam_checkpoint)
        for cam in tqdm(missing, desc="SAM masks"):
            path = mask_dir / f"frame{frame_index(cam.image_name):06d}.png"
            tmp = path.with_name(path.name + ".tmp")
            Image.fromarray(sam.label_map(cam.original_image), mode="L").save(tmp, format="PNG")
            tmp.replace(path)
        del sam
        torch.cuda.empty_cache()
    segmentor = PngLabelSegmentor(str(mask_dir), min_area=100)

    mapper = run_mapping(gaussians, segmentor, train_cams, k_init=args.k_init,
                         iou_threshold=args.iou_threshold)
    n_dropped = drop_small_instances(mapper.lifter, args.min_gaussians)
    n_kept = int((mapper.instance_ids.unique() > 0).sum())
    print(f"Instances: {n_kept} kept, {n_dropped} with < {args.min_gaussians} Gaussians dropped")

    bg = torch.zeros(3, device="cuda")
    preds, gts = [], []
    for cam in tqdm(test_cams, desc="Rendering test views"):
        idx = frame_index(cam.image_name)
        gt = np.array(Image.open(src / "semantic_instance" / f"test_semantic_instance_{idx:04d}.png"))
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = gt.astype(np.int64)
        pred = mapper.labels(cam, PIPE, bg).label_map.clone()
        pred[pred < 0] = 0
        pred = pred.to(torch.int64)
        if pred.shape != gt.shape:
            pred = torch.nn.functional.interpolate(pred[None, None].float(), size=gt.shape,
                                                   mode="nearest").long()[0, 0]
        preds.append(pred.cpu())
        gts.append(torch.from_numpy(gt))

    metric = gaga_metric(torch.stack(preds).cuda(), torch.stack(gts).cuda())
    print(f"\n{scene_name}: mIoU {metric['mean_iou'] * 100:.2f}  "
          f"P@0.5 {metric['precision_05'] * 100:.2f}  R@0.5 {metric['recall_05'] * 100:.2f}")
    metric.update({"scene": scene_name, "instances_kept": n_kept, "config": vars(args)})
    with open(out_dir / "results.json", "w") as f:
        json.dump(metric, f, indent=2)
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source_path", required=True, help="Scene in the COLMAP layout of Gaga")
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--load_iteration", type=int, default=30000)
    p.add_argument("--mask_dir", default=None, help="SAM label maps (default: <scene>/sam_masks)")
    p.add_argument("--sam_checkpoint", default="ckpts/sam_vit_h_4b8939.pth")
    p.add_argument("--output_dir", default="results/replica")
    p.add_argument("--iou_threshold", type=float, default=0.15)
    p.add_argument("--k_init", type=int, default=1024)
    p.add_argument("--min_gaussians", type=int, default=100,
                   help="Drop instances held by fewer Gaussians before evaluation")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
