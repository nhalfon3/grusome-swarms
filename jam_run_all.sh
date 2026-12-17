#!/bin/bash
# Launch one run: train -> resume (spare) -> tests on the best and final checkpoints.
#   bash jam_run_all.sh gnn               # plain GNN
#   bash jam_run_all.sh gru               # GNN + GRU used only while jammed
#   bash jam_run_all.sh gru Jamming_GRU   # same, saved to Data/Jamming_GRU instead of RUN_NAME
# Settings come from run_settings.sh. Tests: no jamming, plus every setting in TEST_JAM.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${1:-}
case $MODEL in gnn|gru) ;; *) echo "Usage: bash jam_run_all.sh gnn|gru [run name]"; exit 1 ;; esac
source ./run_settings.sh
RUN_NAME=${2:-$RUN_NAME}
# The jobs get these values, so later edits to run_settings.sh don't change this run.
export MODEL RUN_NAME JAM_ZONES JAM_R JAM_P GNN_JAM_TRAIN GNN_CKPT
if [ "$MODEL" = gru ] && [ ! -f "$GNN_CKPT" ]; then
  echo "Trained GNN not found at $GNN_CKPT (see GNN_CKPT in run_settings.sh)"; exit 1
fi
mkdir -p logs "Data/$RUN_NAME"
echo "Run $RUN_NAME: $MODEL, $JAM_ZONES zones, radius $JAM_R, p=$JAM_P"

t1=$(sbatch --parsable -J jam-$MODEL-train jam_train.sbatch)
t2=$(sbatch --parsable -J jam-$MODEL-resume --dependency=afterany:$t1 --kill-on-invalid-dep=yes jam_resume.sbatch)
dep="--dependency=afterany:$t2 --kill-on-invalid-dep=yes"

tests=""
for ckpt in --best_epoch --lastest_epoch; do
  export CKPT=$ckpt
  tests="$tests $(sbatch --parsable -J jam-$MODEL-test $dep jam_test.sbatch)"          # no jamming
  for s in $TEST_JAM; do
    IFS=: read -r n r p <<< "$s"
    tests="$tests $(sbatch --parsable -J jam-$MODEL-test $dep jam_test.sbatch --jam_mode zone --jam_num_zones $n --jam_zone_radius $r --jam_zone_prob ${p:-1} --jam_seed 0)"
  done
done
echo "Submitted: train=$t1 resume=$t2 tests=$tests"
