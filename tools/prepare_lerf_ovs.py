"""Rasterise the LERF-OVS polygon annotations into per-query masks.

Reads ``<root>/label/<scene>/frame_XXXXX.json`` (LangSplat release) and writes
``<root>/<scene>/segmentations/<frame>/<query>.png`` (white RGBA masks) together
with ``classes.txt``, the layout read by eval_lerf_ovs.py.

Example:
    python tools/prepare_lerf_ovs.py --root data/lerf_ovs
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCENES = ["figurines", "ramen", "teatime", "waldo_kitchen"]


def convert_scene(root: Path, scene: str) -> None:
    label_dir = root / "label" / scene
    out_dir = root / scene / "segmentations"
    classes = set()
    for jf in sorted(p for p in label_dir.iterdir() if p.suffix == ".json"):
        data = json.loads(jf.read_text())
        h, w = data["info"]["height"], data["info"]["width"]
        frame_dir = out_dir / f"{int(jf.stem.split('_')[-1]):02d}"
        frame_dir.mkdir(parents=True, exist_ok=True)

        masks = {}
        for obj in data["objects"]:
            cat = obj["category"]
            classes.add(cat)
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(obj["segmentation"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255)
            masks[cat] = np.maximum(masks[cat], mask) if cat in masks else mask

        for cat, mask in masks.items():
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[mask > 0] = 255
            Image.fromarray(rgba).save(frame_dir / f"{cat}.png")
    (out_dir / "classes.txt").write_text("".join(c + "\n" for c in sorted(classes)))
    print(f"{scene}: {len(classes)} queries")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/lerf_ovs")
    p.add_argument("--scenes", nargs="+", default=SCENES)
    args = p.parse_args()
    for s in args.scenes:
        convert_scene(Path(args.root), s)
