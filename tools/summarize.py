"""Print per-scene and mean metrics of one or more result directories.

Example:
    python tools/summarize.py results/lerf_ovs results/replica
"""

import json
import sys
from pathlib import Path

METRICS = [("miou", "mIoU"), ("macc_025", "mAcc@0.25"),
           ("mean_iou", "mIoU"), ("precision_05", "P@0.5"), ("recall_05", "R@0.5"),
           ("mean_dice", "Dice"), ("pixel_acc", "Acc")]


def summarize(root: Path) -> None:
    rows = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/results.json"))}
    if not rows:
        return
    keys = [(k, name) for k, name in METRICS if all(k in r for r in rows.values())]
    print(f"\n{root}")
    print(f"  {'scene':<16s}" + "".join(f"{name:>11s}" for _, name in keys))
    for scene, r in rows.items():
        print(f"  {scene:<16s}" + "".join(f"{r[k] * 100:11.2f}" for k, _ in keys))
    means = [sum(r[k] for r in rows.values()) / len(rows) * 100 for k, _ in keys]
    print(f"  {'mean':<16s}" + "".join(f"{m:11.2f}" for m in means))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        summarize(Path(d))
