#!/bin/bash
set -euo pipefail
cd ~/scratch/magat_pathplanning

HOURS=${HOURS:-16:00:00}
NRESUME=${NRESUME:-1}

prev=$(sbatch --parsable -t $HOURS train_gru.sbatch)
ids="train=$prev"
for i in $(seq 1 $NRESUME); do
  prev=$(sbatch --parsable -t $HOURS --dependency=afterany:$prev resume_gru.sbatch)
  ids="$ids resume$i=$prev"
done

dep="--dependency=afterany:$prev"
tests=""
for ckpt in --best_epoch --lastest_epoch; do
  export CKPT=$ckpt
  tests="$tests $(sbatch --parsable $dep test_gru.sbatch)"
done
echo "Submitted: $ids tests=$tests"