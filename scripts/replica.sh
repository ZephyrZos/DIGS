#!/bin/bash
# Replica (Gaga protocol): reconstruction and evaluation. SAM masks are produced on the first run.
#   bash scripts/replica.sh [scene ...]
# Environment: DATA (default data/replica), OUT (default output).
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data/replica}; OUT=${OUT:-output}
SCENES=${@:-"office_0 office_1 office_2 office_3 office_4 room_0 room_1 room_2"}

for s in $SCENES; do
  model=$OUT/replica/$s
  [ -f $model/point_cloud/iteration_30000/point_cloud.ply ] || python train.py -s $DATA/$s -m $model --eval
  python eval_replica.py -s $DATA/$s -m $model --output_dir results/replica
done
python tools/summarize.py results/replica
