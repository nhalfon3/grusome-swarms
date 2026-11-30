#!/bin/bash
#SBATCH -J gru-test
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x-%j.out
# Tests the best checkpoint by default. For the final (last-epoch) checkpoint:
#   CKPT=--lastest_epoch sbatch test_gnn.sbatch [--jam_* options]
source ~/scratch/magat_pathplanning/flags_gru.sh
ID=$(latest_id)
[ -n "$ID" ] || { echo "No trained model found in $EXP"; exit 1; }
read TR TE VA < $DATA/split_counts.txt
echo "Testing model $ID, checkpoint ${CKPT:---best_epoch}, on $TE test cases, extra options: $*"
python main.py $CONFIG --mode test ${CKPT:---best_epoch} --test_general --log_time_trained $ID \
  $MODEL_FLAGS --trained_map_w 20 --trained_map_density 1 \
  --list_map_w 20 --list_agents 10 --list_num_testset $TE \
  --action_select exp_multinorm --test_num_processes 2 --tb_ExpName $TB_NAME "$@"
