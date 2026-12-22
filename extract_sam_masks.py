"""Extract class-agnostic SAM ViT-H masks for every image of a scene.

Each image gives <out>/<image>.npz with one [H, W] int32 label map (key
"default", -1 = empty) at the original resolution. The automatic masks are
painted in ascending score order, following the mask extraction of OpenSplat3D.

Example:
    python extract_sam_masks.py --images data/lerf_ovs/figurines/images \
        --output data/lerf_ovs/figurines/sam_masks
"""

import argparse
import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from tqdm import tqdm

from digs.sam_utils import to_label_map

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main(args):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in Path(args.images).iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if args.max_images:
        images = images[:args.max_images]

    sam = sam_model_registry["vit_h"](checkpoint=args.sam_checkpoint).cuda().eval()
    generator = SamAutomaticMaskGenerator(sam, min_mask_region_area=0)
    with torch.no_grad():
        for path in tqdm(images, desc="SAM"):
            dst = out / f"{path.stem}.npz"
            if dst.exists():
                continue
            rgb = iio.imread(path)
            label = to_label_map(generator.generate(rgb), rgb.shape[:2])
            tmp = dst.with_name(dst.name + ".tmp")  # renamed when complete, so interrupted runs can resume
            with open(tmp, "wb") as f:
                np.savez(f, default=label)
            os.replace(tmp, dst)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="Directory of input images")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--sam_checkpoint", default="ckpts/sam_vit_h_4b8939.pth")
    p.add_argument("--max_images", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
