#!/bin/bash
#SBATCH -J magat-gen
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags.sh
cd offlineExpert

python Generate_cropmap.py --random_map --gen_CasePool --gen_map_type random --chosen_solver ECBS \
  --map_width 100 --map_density 0.1 --map_complexity 0.002 --num_agents 50 \
  --num_dataset 1000 --num_caseSetup_pEnv 50 --path_save ../Data/Full/SourceMaps

python CasesSolver_cropfromMap_fixedLength.py --loadmap_TYPE random --random_map --gen_CasePool \
  --chosen_solver ECBS --map_width 20 --map_density 0.1 --map_complexity 0.005 --num_agents 10 \
  --num_dataset 50000 --num_caseSetup_pEnv 50 --timeout 30 --num_processes 24 \
  --path_save ../Data/Full/Solutions --path_loadSourceMap ../Data/Full/SourceMaps/map100x100_density_p1

python DataGen_Transformer_split_IDMap.py --num_agents 10 --map_w 20 --map_density 0.1 \
  --div_train 21000 --div_valid 4500 --div_test 4500 \
  --div_train_IDMap 0 --div_test_IDMap 427 --div_valid_IDMap 800 --maxNum_Map 1000 \
  --solCases_dir ../Data/Full/Solutions --dir_SaveData ../Data/Full/Training --guidance Project_G

n=$(ls ../Data/Full/Training/map20x20_density_p1/10_Agent/train | wc -l)
echo "Training files: $n"
if [ "$n" -lt 21000 ]; then echo "Not enough training data"; exit 1; fi