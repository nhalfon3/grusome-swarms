#!/bin/bash
#SBATCH -J magat-test
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=32G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags.sh
ID=$(latest_id); echo "Testing model $ID"
python main.py configs/dcpGAT_OE_Random.json --mode test --best_epoch --test_general \
  --log_time_trained $ID $MODEL_FLAGS --trained_map_w 20 --trained_map_density 1 \
  --list_map_w 20 --list_agents 10 --list_num_testset 4500 \
  --action_select exp_multinorm --test_num_processes 4 --tb_ExpName MAGAT_10pct_test "$@"