#!/bin/bash
# Generate -> train -> resume (spare) -> tests. Each test runs on the best and the final checkpoint.
set -euo pipefail
cd ~/scratch/magat_pathplanning
gen=$(sbatch --parsable gen_cbs.sbatch)
t1=$(sbatch --parsable --dependency=afterok:$gen --kill-on-invalid-dep=yes train_gnn.sbatch)
t2=$(sbatch --parsable --dependency=afterok:$gen,afterany:$t1 --kill-on-invalid-dep=yes resume_gnn.sbatch)
dep="--dependency=afterok:$gen,afterany:$t2 --kill-on-invalid-dep=yes"

tests=""
for ckpt in --best_epoch --lastest_epoch; do
  export CKPT=$ckpt
  tests="$tests $(sbatch --parsable $dep test_gnn.sbatch)"                                    # no jamming
  tests="$tests $(sbatch --parsable $dep test_gnn.sbatch --jam_mode zone --jam_num_zones 1 --jam_zone_radius 3 --jam_seed 0)"
  tests="$tests $(sbatch --parsable $dep test_gnn.sbatch --jam_mode zone --jam_num_zones 2 --jam_zone_radius 3 --jam_seed 0)"
  tests="$tests $(sbatch --parsable $dep test_gnn.sbatch --jam_mode zone --jam_num_zones 3 --jam_zone_radius 3 --jam_seed 0)"
done
echo "Submitted: generate=$gen train=$t1 resume=$t2 tests=$tests"
