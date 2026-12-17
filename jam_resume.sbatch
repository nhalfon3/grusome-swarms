#!/bin/bash
#SBATCH -J jam-resume
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:V100:1
#SBATCH --mem-per-gpu=64G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x-%j.out
source ./jam_flags.sh
ID=$(latest_id)
[ -n "$ID" ] || { echo "No trained model found in $EXP"; exit 1; }
echo "Run $RUN_NAME, model $MODEL: resuming $ID (the log should say 'Checkpoint loaded successfully', not 'First time to train')"
start_watchdog 90 6000000
python main.py $CONFIG --mode train $MODEL_FLAGS $TRAIN_FLAGS \
  --con_train --log_time_trained $ID --lastest_epoch
