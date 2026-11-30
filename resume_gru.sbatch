#!/bin/bash
#SBATCH -J gru-resume
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags_gru.sh
ID=$(latest_id)
[ -n "$ID" ] || { echo "No trained model found in $EXP"; exit 1; }
echo "Resuming model $ID (the log should say 'Checkpoint loaded successfully', not 'First time to train')"
start_watchdog 90 6000000
python main.py $CONFIG --mode train $MODEL_FLAGS $TRAIN_FLAGS \
  --con_train --log_time_trained $ID --lastest_epoch
