#!/bin/bash
#SBATCH -J magat-resume
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=32G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags.sh
ID=$(latest_id); echo "Resuming model $ID"
python main.py configs/dcpGAT_OE_Random.json --mode train $MODEL_FLAGS $TRAIN_FLAGS \
  --con_train --log_time_trained $ID --lastest_epoch