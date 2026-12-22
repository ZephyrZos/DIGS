"""Write the train/test split files of the Gaga Replica scenes.

Gaga names its views ``train_rgb_XXXX`` and ``test_rgb_XXXX``. The scene loader
uses ``train_split.txt`` and ``test_split.txt`` in the scene directory instead
of the default every-8th-view split.

Example:
    python tools/prepare_replica.py --root data/replica
"""

import argparse
from pathlib import Path

SCENES = ["office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/replica")
    p.add_argument("--scenes", nargs="+", default=SCENES)
    args = p.parse_args()
    for s in args.scenes:
        scene = Path(args.root) / s
        names = sorted(p.stem for p in (scene / "input").iterdir() if p.suffix.lower() == ".png")
        for split in ("train", "test"):
            sel = [n for n in names if n.startswith(f"{split}_rgb")]
            (scene / f"{split}_split.txt").write_text("".join(n + "\n" for n in sel))
        print(f"{s}: {sum(n.startswith('train_rgb') for n in names)} train / "
              f"{sum(n.startswith('test_rgb') for n in names)} test views")
