#!/bin/bash
#SBATCH -J gru-sweep
#SBATCH -p ice-gpu
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags_gru.sh
cd ~/scratch/magat_pathplanning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
RUN=${RUN:?set RUN}
EPOCHS=${EPOCHS:?set EPOCHS}
read TR TE VA < $DATA/split_counts.txt
for E in $EPOCHS; do
  F=$EXP/$RUN/checkpoints/checkpoint_$(printf %03d $E).pth.tar
  echo "=== run $RUN file epoch $E ==="
  [ -f $F ] || { echo "missing $F"; continue; }
  timeout 40m python main.py $CONFIG --mode test --test_epoch $E --test_general --log_time_trained $RUN $MODEL_FLAGS --trained_map_w 20 --trained_map_density 1 --list_map_w 20 --list_agents 10 --list_num_testset $TE --action_select exp_multinorm --test_num_processes 2 --tb_ExpName $TB_NAME
  echo "exit code $? for file epoch $E"
done