#!/bin/bash
# LERF-OVS: reconstruction, SAM masks and evaluation, with the same settings for every scene.
#   bash scripts/lerf_ovs.sh [scene ...]
# Environment: DATA (default data/lerf_ovs), OUT (default output).
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/lerf_ovs}; OUT=${OUT:-output}
SCENES=${@:-"figurines ramen teatime waldo_kitchen"}

for s in $SCENES; do
  model=$OUT/lerf_ovs/$s
  [ -f $model/point_cloud/iteration_30000/point_cloud.ply ] || python train.py -s $DATA/$s -m $model --eval
  python extract_sam_masks.py --images $DATA/$s/images --output $DATA/$s/sam_masks
  python eval_lerf_ovs.py -s $DATA/$s -m $model --mask_dir $DATA/$s/sam_masks --output_dir results/lerf_ovs
done
python tools/summarize.py results/lerf_ovs
