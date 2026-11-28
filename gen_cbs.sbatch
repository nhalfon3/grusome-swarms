#!/bin/bash
#SBATCH -J gnn-gen
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -eo pipefail
source ~/scratch/magat_pathplanning/flags_gnn.sh
D=../$DATA
cd offlineExpert
start_watchdog 30 4000000          # baseline: kill cbs after 30 s or 4 GB

# 1. 600 source maps, 100x100, 10% obstacles
python Generate_cropmap.py --random_map --gen_CasePool --gen_map_type random --chosen_solver CBS \
  --map_width 100 --map_density 0.1 --map_complexity 0.002 --num_agents 50 \
  --num_dataset 600 --num_caseSetup_pEnv 50 --path_save $D/maps
echo "Source maps: $(ls $D/maps/map100x100_density_p1/mapSet | wc -l) (expect 600)"

# 2. 30,000 cases (600 maps x 50), solved with CBS, 20-second timeout
python CasesSolver_cropfromMap_fixedLength.py --loadmap_TYPE random --random_map --gen_CasePool \
  --chosen_solver CBS --map_width 20 --map_density 0.1 --map_complexity 0.005 --num_agents 10 \
  --num_dataset 30000 --num_caseSetup_pEnv 50 --timeout 20 --num_processes 20 \
  --path_save $D/solutions --path_loadSourceMap $D/maps/map100x100_density_p1
kill $WATCHDOG

# 3. Delete empty solutions, then count each split by map ID:
#    maps 0-419 train, 420-509 test, 510-599 validation (as the baseline)
O=$D/solutions/map20x20_density_p1/10_Agent/output_CBS
find "${O:?}" -empty -print -delete
read TR TE VA < <(ls "${O:?}" | sed 's/.*IDMap\([0-9]*\).*/\1/' | \
  awk '{m=$1+0; if(m<420)a++; else if(m<510)b++; else c++} END{print a+0, b+0, c+0}')
echo "Solved: train $TR  test $TE  valid $VA"
echo "$TR $TE $VA" > $D/split_counts.txt       # test_gnn.sbatch reads the test count from here

# 4. Convert to training files at commR 5
python DataGen_Transformer_split_IDMap.py --num_agents 10 --map_w 20 --map_density 0.1 \
  --chosen_solver CBS --div_train $TR --div_valid $VA --div_test $TE \
  --div_train_IDMap 0 --div_test_IDMap 420 --div_valid_IDMap 510 --maxNum_Map 600 \
  --solCases_dir $D/solutions --dir_SaveData $D/dataset --guidance Project_G --commR 5

# 5. Every split must match its solved count
S=$D/dataset/map20x20_density_p1/10_Agent
for pair in "train $TR" "valid $VA" "test $TE"; do
  set -- $pair
  n=$(ls $S/$1 | wc -l)
  echo "$1: $n / $2"
  [ "$n" -eq "$2" ] || { echo "Conversion short for $1"; exit 1; }
done
