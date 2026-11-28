#!/bin/bash
#SBATCH -J gnn-train
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags_gnn.sh
start_watchdog 90 6000000          # baseline: online expert cbs, 90 s or 6 GB
python main.py $CONFIG --mode train $MODEL_FLAGS $TRAIN_FLAGS
