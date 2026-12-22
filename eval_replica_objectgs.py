"""Replica evaluation under the semantic segmentation protocol of ObjectGS.

The scenes are the Replica sequences of NICE-SLAM with the per-frame class
labels of Hier-SLAM. Every 8th frame is a test view. The other frames are
mapped with one mask per ground-truth class, and each instance takes the class
of the last mask it was matched to. Class maps rendered at the test views are
scored with the metrics of ObjectGS: IoU and Dice per class with at least 100
pixels, averaged within a view and then over views, and pixel accuracy over
the whole image after setting predictions on background pixels to background.

Example:
    python eval_replica_objectgs.py -s data/replica_slam/office0 -m output/replica_objectgs/office0
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from digs.mapper import SemanticMapper
from digs.pipeline import PIPE
from digs.segmentors import ClassLabelSegmentor, frame_index
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import loadCam


def objectgs_metrics(pred: torch.Tensor, gt: torch.Tensor, min_pixels: int = 100):
    """Mean IoU, mean Dice and pixel accuracy of one view (``metrics.py`` of ObjectGS)."""
    pred = pred.clone()
    pred[gt == 0] = 0
    acc = (pred == gt).float().mean().item()
    ious, dices = [], []
    for c in gt.unique().tolist():
        if c == 0:
            continue
        g = gt == c
        n_gt = g.sum().item()
        if n_gt < min_pixels:
            continue
        p = pred == c
        inter, n_pred = (p & g).sum().item(), p.sum().item()
        ious.append(inter / (n_pred + n_gt - inter + 1e-6))
        dices.append(2.0 * inter / (n_pred + n_gt + 1e-6))
    if not ious:
        return float("nan"), float("nan"), acc
    return float(np.mean(ious)), float(np.mean(dices)), acc


def main(args):
    torch.set_grad_enabled(False)
    src = Path(args.source_path)
    out_dir = Path(args.output_dir) / src.name
    out_dir.mkdir(parents=True, exist_ok=True)

    info = readColmapSceneInfo(path=str(src), images="images", eval=True)
    train_infos = sorted(info.train_cameras, key=lambda c: c.image_name)
    test_infos = sorted(info.test_cameras, key=lambda c: c.image_name)
    cam_args = Namespace(resolution=-1, data_device="cpu")

    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(str(Path(args.model_path) / f"point_cloud/iteration_{args.load_iteration}/point_cloud.ply"))

    segmentor = ClassLabelSegmentor(str(src / "semantic_class"), min_area=args.min_area)
    mapper = SemanticMapper(gaussians, segmentor, k_init=args.k_init, iou_threshold=args.iou_threshold)
    bg = torch.zeros(3, device="cuda")
    instance_class = {}
    for i, cam_info in enumerate(tqdm(train_infos, desc="Mapping")):
        phi = mapper.step(loadCam(cam_args, i, cam_info, 1.0), PIPE, bg)
        instance_class.update({gid: class_id for class_id, gid in phi.items()})

    lut = torch.zeros(max(mapper.lifter.H.shape[1], max(instance_class, default=0) + 1),
                      dtype=torch.int64, device="cuda")
    for gid, class_id in instance_class.items():
        lut[gid] = class_id

    ious, dices, accs = [], [], []
    for i, cam_info in enumerate(tqdm(test_infos, desc="Rendering test views")):
        cam = loadCam(cam_args, i, cam_info, 1.0)
        label_map = mapper.labels(cam, PIPE, bg).label_map.long().clamp(min=0)
        pred = lut[label_map]
        gt = np.array(Image.open(src / "semantic_class" / f"semantic_class_{frame_index(cam.image_name)}.png"))
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = torch.from_numpy(gt.astype(np.int64)).cuda()
        if gt.shape != pred.shape:
            gt = torch.nn.functional.interpolate(gt[None, None].float(), size=pred.shape,
                                                 mode="nearest").long()[0, 0]
        iou, dice, acc = objectgs_metrics(pred, gt)
        ious.append(iou)
        dices.append(dice)
        accs.append(acc)

    result = {"scene": src.name, "mean_iou": float(np.nanmean(ious)), "mean_dice": float(np.nanmean(dices)),
              "pixel_acc": float(np.nanmean(accs)), "num_test_views": len(test_infos),
              "num_instances": int((mapper.instance_ids.unique() > 0).sum()), "config": vars(args)}
    print(f"\n{src.name}: IoU {result['mean_iou'] * 100:.2f}  Dice {result['mean_dice'] * 100:.2f}  "
          f"Acc {result['pixel_acc'] * 100:.2f}")
    with open(out_dir / "results.json", "w") as f:
        json.dump(result, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source_path", required=True, help="Scene prepared by tools/prepare_replica_objectgs.py")
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--load_iteration", type=int, default=30000)
    p.add_argument("--output_dir", default="results/replica_objectgs")
    p.add_argument("--iou_threshold", type=float, default=0.15)
    p.add_argument("--k_init", type=int, default=1024)
    p.add_argument("--min_area", type=int, default=100, help="Drop class masks with fewer pixels")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
