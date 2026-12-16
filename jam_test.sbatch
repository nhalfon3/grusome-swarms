#!/bin/bash
#SBATCH -J jam-test
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out
# Tests the best checkpoint by default; CKPT=--lastest_epoch for the final one.
# Extra options (the --jam_* settings) are passed on to main.py.
source ./jam_flags.sh
ID=$(latest_id)
[ -n "$ID" ] || { echo "No trained model found in $EXP"; exit 1; }
read TR TE VA < $DATA/split_counts.txt
echo "Run $RUN_NAME, model $MODEL: testing $ID, checkpoint ${CKPT:---best_epoch}, on $TE cases, options: $*"
python main.py $CONFIG --mode test ${CKPT:---best_epoch} --test_general --log_time_trained $ID \
  $MODEL_FLAGS --trained_map_w 20 --trained_map_density 1 \
  --list_map_w 20 --list_agents 10 --list_num_testset $TE \
  --action_select exp_multinorm --test_num_processes 2 --tb_ExpName $TB_NAME "$@"
