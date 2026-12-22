"""LERF-OVS evaluation (OpenGaussian 3D-native protocol).

Runs class-agnostic mapping on a trained Mip-Splatting scene, encodes the
stable instances with CLIP from isolated renders and retrieves them with the
text queries.

Example:
    python eval_lerf_ovs.py -s data/lerf_ovs/figurines -m output/lerf_ovs/figurines \
        --mask_dir data/lerf_ovs/figurines/sam_masks --output_dir results/lerf_ovs
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from digs.clip_model import CLIPModel
from digs.encoding import clip_instance_embeddings, match_relative
from digs.metrics import evaluate_queries, load_segmentation_gt
from digs.pipeline import (PIPE, cameras_by_index, load_scene, mapping_cameras,
                           ranked_instances, run_mapping, stability_filter, views_by_area)
from digs.segmentors import LabelMapSegmentor


def main(args):
    torch.set_grad_enabled(False)
    gaussians, scene = load_scene(args.source_path, args.model_path, args.load_iteration)
    all_cams = scene.getTrainCameras() + scene.getTestCameras()
    by_idx = cameras_by_index(all_cams)

    annotations, queries, gt_frames = load_segmentation_gt(Path(args.source_path))
    scene_name = Path(args.source_path).name
    out_dir = Path(args.output_dir) / scene_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Stage 1: class-agnostic mapping.
    mapper = run_mapping(gaussians, LabelMapSegmentor(args.mask_dir, min_area=args.min_area),
                         mapping_cameras(all_cams), k_init=args.k_init,
                         iou_threshold=args.iou_threshold, tau=args.tau, decay=args.decay,
                         top_m=args.top_m)
    counts = stability_filter(mapper, args.match_min, args.miss_max, args.min_instances)
    print(f"Instances: {counts}")
    ranked = ranked_instances(mapper)
    views = views_by_area(mapper, scene.getTrainCameras(), [r[0] for r in ranked])

    # Stage 2: instance encoding and retrieval.
    clip = CLIPModel()
    text_emb = clip.embed_text([clip.prompt_template.format(q) for q in queries])
    inst = clip_instance_embeddings(mapper, gaussians, clip, ranked, views, num_views=args.num_views)
    matches = match_relative(inst, text_emb, queries, clip, threshold=args.rel_threshold,
                             sim_abs_min=args.sim_abs_min)
    torch.save(inst, out_dir / "instance_embeddings.pth")

    # Prediction: union of the matched instances in the rendered instance map.
    bg = torch.zeros(3, device="cuda")
    predictions, label_maps = {}, {}
    for idx in gt_frames:
        lm = mapper.labels(by_idx[idx], PIPE, bg).label_map.cpu().numpy()
        label_maps[str(idx)] = lm
        predictions[idx] = {q: np.isin(lm, ids) for q, ids in matches.items()}
    np.savez_compressed(out_dir / "label_maps.npz", **label_maps)

    metrics = evaluate_queries(annotations, predictions)
    print(f"\n{scene_name}: mIoU {metrics['miou'] * 100:.2f}  mAcc@0.25 {metrics['macc_025'] * 100:.2f}")
    for q in sorted(metrics["miou_per_class"]):
        print(f"  {q:<32s} {metrics['miou_per_class'][q] * 100:6.2f}")

    record = {
        "scene": scene_name, "miou": metrics["miou"], "macc_025": metrics["macc_025"],
        "macc_05": metrics["macc_05"], "miou_per_class": metrics["miou_per_class"],
        "matches": matches, "instances": counts, "config": vars(args),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(record, f, indent=2)
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source_path", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--load_iteration", type=int, default=-1)
    p.add_argument("--mask_dir", required=True, help="SAM masks from extract_sam_masks.py")
    p.add_argument("--output_dir", default="results/lerf_ovs")
    # Mapping
    p.add_argument("--iou_threshold", type=float, default=0.3)
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--decay", type=float, default=0.95)
    p.add_argument("--top_m", type=int, default=3)
    p.add_argument("--k_init", type=int, default=256, help="Initial size of the instance ID registry")
    p.add_argument("--min_area", type=int, default=100, help="Drop SAM masks with fewer pixels")
    # Stability filter
    p.add_argument("--match_min", type=int, default=30)
    p.add_argument("--miss_max", type=int, default=30)
    p.add_argument("--min_instances", type=int, default=30)
    # Encoding and retrieval
    p.add_argument("--num_views", type=int, default=5, help="Views per instance")
    p.add_argument("--rel_threshold", type=float, default=0.85, help="Relative similarity threshold")
    p.add_argument("--sim_abs_min", type=float, default=0.5, help="Minimum best similarity of a query")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
