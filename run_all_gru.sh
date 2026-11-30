#!/bin/bash
set -euo pipefail
cd ~/scratch/magat_pathplanning

# bash run_all_gru.sh                       submits data generation too
# GEN_ID=<job id> bash run_all_gru.sh       reuses a generation job already submitted
# HOURS=8:00:00 NRESUME=3 bash run_all_gru.sh   job length and number of resume jobs
HOURS=${HOURS:-8:00:00}
NRESUME=${NRESUME:-3}

gen=${GEN_ID:-$(sbatch --parsable gen_cbs.sbatch)}
prev=$(sbatch --parsable -t $HOURS --dependency=afterok:$gen --kill-on-invalid-dep=yes train_gru.sbatch)
ids="train=$prev"
for i in $(seq 1 $NRESUME); do
  prev=$(sbatch --parsable -t $HOURS --dependency=afterok:$gen,afterany:$prev --kill-on-invalid-dep=yes resume_gru.sbatch)
  ids="$ids resume$i=$prev"
done

dep="--dependency=afterok:$gen,afterany:$prev --kill-on-invalid-dep=yes"
tests=""
for ckpt in --best_epoch --lastest_epoch; do
  export CKPT=$ckpt
  tests="$tests $(sbatch --parsable $dep test_gru.sbatch)"
done
echo "Submitted: generate=$gen $ids tests=$tests"