#!/bin/bash
#SBATCH -J gru-jamtest
#SBATCH -p ice-gpu
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out
source ~/scratch/magat_pathplanning/flags_gru.sh
cd ~/scratch/magat_pathplanning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
RUN=${RUN:-$(latest_id)}
CKPT=${CKPT:---best_epoch}
JAM=${JAM-"--jam_mode zone --jam_num_zones 3 --jam_zone_radius 5 --jam_seed 0"}
read TR TE VA < $DATA/split_counts.txt
echo "Testing run $RUN, checkpoint $CKPT, jamming: ${JAM:-none}"
python main.py $CONFIG --mode test $CKPT --test_general --log_time_trained $RUN $MODEL_FLAGS --trained_map_w 20 --trained_map_density 1 --list_map_w 20 --list_agents 10 --list_num_testset $TE --action_select exp_multinorm --test_num_processes 2 --tb_ExpName $TB_NAME $JAM
echo "exit code $?"