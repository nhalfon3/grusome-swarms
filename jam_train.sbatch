#!/bin/bash
#SBATCH -J jam-train
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
source ./jam_flags.sh
echo "Run $RUN_NAME, model $MODEL: training into $EXP"
if [ "$MODEL" = gru ]; then
  [ -f "$GNN_CKPT" ] || { echo "Trained GNN not found at $GNN_CKPT"; exit 1; }
fi
start_watchdog 90 6000000
python main.py $CONFIG --mode train $MODEL_FLAGS $TRAIN_FLAGS
