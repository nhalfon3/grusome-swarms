#!/bin/bash
set -euo pipefail   # stop at the first failed submission instead of half-submitting the chain
cd ~/scratch/magat_pathplanning
gen=$(sbatch --parsable gen.sbatch)
t1=$(sbatch --parsable --dependency=afterok:$gen --kill-on-invalid-dep=yes train.sbatch)
t2=$(sbatch --parsable --dependency=afterok:$gen,afterany:$t1 --kill-on-invalid-dep=yes resume.sbatch)
t3=$(sbatch --parsable --dependency=afterok:$gen,afterany:$t2 --kill-on-invalid-dep=yes resume.sbatch)
# Zone-jamming tests (all wait for training): the training setting, then two harder ones
dep="--dependency=afterok:$gen,afterany:$t3 --kill-on-invalid-dep=yes"
tests="$(sbatch --parsable $dep test.sbatch --jam_mode zone --jam_num_zones 1 --jam_zone_radius 3 --jam_seed 0)"
tests="$tests $(sbatch --parsable $dep test.sbatch --jam_mode zone --jam_num_zones 2 --jam_zone_radius 3 --jam_seed 0)"
tests="$tests $(sbatch --parsable $dep test.sbatch --jam_mode zone --jam_num_zones 3 --jam_zone_radius 3 --jam_seed 0)"
# Optional: uncomment to also test with no jamming, for comparison
# tests="$tests $(sbatch --parsable $dep test.sbatch)"
echo "Submitted: generate=$gen train=$t1 resume=$t2,$t3 tests=$tests"s