"""Convert the NICE-SLAM Replica sequences to the COLMAP layout read by train.py.

Each scene folder (``results/``, ``semantic_class/``, ``traj.txt``) receives

  images/              links to results/frame*.jpg
  sparse/0/            cameras.txt and images.txt with the ground-truth poses,
                       points3D.ply back-projected from the depth maps of the
                       training views

``train.py --eval`` then holds out every 8th frame, the test split of ObjectGS.

Example:
    python tools/prepare_replica_objectgs.py --root data/replica_slam
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene.colmap_loader import rotmat2qvec  # noqa: E402

SCENES = ["office0", "office1", "office2", "office3", "office4", "room0", "room1", "room2"]
LLFFHOLD = 8


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements[:] = list(map(tuple, np.concatenate([xyz, np.zeros_like(xyz), rgb], axis=1)))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


def backproject(scene: Path, c2w: np.ndarray, cam: dict, frames, pixel_step: int, voxel: float):
    h, w = cam["h"], cam["w"]
    v, u = np.mgrid[0:h:pixel_step, 0:w:pixel_step]
    points, colors = [], []
    for i in frames:
        depth = np.array(Image.open(scene / "results" / f"depth{i:06d}.png"))[v, u] / cam["scale"]
        rgb = np.array(Image.open(scene / "results" / f"frame{i:06d}.jpg").convert("RGB"))[v, u]
        valid = depth > 0
        z = depth[valid]
        p_cam = np.stack([(u[valid] - cam["cx"]) * z / cam["fx"], (v[valid] - cam["cy"]) * z / cam["fy"], z], 1)
        points.append(p_cam @ c2w[i, :3, :3].T + c2w[i, :3, 3])
        colors.append(rgb[valid])
    points, colors = np.concatenate(points), np.concatenate(colors)
    _, keep = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
    return points[keep], colors[keep]


def prepare(scene: Path, cam: dict, frame_step: int, pixel_step: int, voxel: float) -> None:
    c2w = np.loadtxt(scene / "traj.txt").reshape(-1, 4, 4)
    n = c2w.shape[0]
    names = [f"frame{i:06d}.jpg" for i in range(n)]

    (scene / "images").mkdir(exist_ok=True)
    for name in names:
        link = scene / "images" / name
        if not link.exists():
            os.symlink(Path("..") / "results" / name, link)

    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {cam['w']} {cam['h']} {cam['fx']!r} {cam['fy']!r} {cam['cx']!r} {cam['cy']!r}\n")
    lines = []
    for i, name in enumerate(names):
        w2c = np.linalg.inv(c2w[i])
        q, t = rotmat2qvec(w2c[:3, :3]), w2c[:3, 3]
        lines.append(" ".join([str(i + 1), *map(repr, q.tolist()), *map(repr, t.tolist()), "1", name]) + "\n\n")
    (sparse / "images.txt").write_text("".join(lines))

    train = [i for i in range(n) if i % LLFFHOLD != 0][::frame_step]
    xyz, rgb = backproject(scene, c2w, cam, train, pixel_step, voxel)
    write_ply(sparse / "points3D.ply", xyz, rgb)
    print(f"{scene.name}: {n} frames, {len(xyz)} initial points from {len(train)} training views")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/replica_slam")
    p.add_argument("--scenes", nargs="+", default=SCENES)
    p.add_argument("--cam_params", default=None, help="Default: <root>/cam_params.json")
    p.add_argument("--frame_step", type=int, default=10, help="Use every n-th training view for the points")
    p.add_argument("--pixel_step", type=int, default=8)
    p.add_argument("--voxel", type=float, default=0.02, help="Voxel size (m) for point downsampling")
    args = p.parse_args()
    cam = json.loads(Path(args.cam_params or Path(args.root) / "cam_params.json").read_text())["camera"]
    for s in args.scenes:
        prepare(Path(args.root) / s, cam, args.frame_step, args.pixel_step, args.voxel)
