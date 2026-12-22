#!/bin/bash
# Replica (ObjectGS protocol): COLMAP layout with ground-truth poses, reconstruction and evaluation.
#   bash scripts/replica_objectgs.sh [scene ...]
# Environment: DATA (default data/replica_slam), OUT (default output).
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/replica_slam}; OUT=${OUT:-output}
SCENES=${@:-"office0 office1 office2 office3 office4 room0 room1 room2"}

for s in $SCENES; do
  [ -f $DATA/$s/sparse/0/points3D.ply ] || python tools/prepare_replica_objectgs.py --root $DATA --scenes $s
  model=$OUT/replica_objectgs/$s
  [ -f $model/point_cloud/iteration_30000/point_cloud.ply ] || python train.py -s $DATA/$s -m $model --eval
  python eval_replica_objectgs.py -s $DATA/$s -m $model --output_dir results/replica_objectgs
done
python tools/summarize.py results/replica_objectgs
