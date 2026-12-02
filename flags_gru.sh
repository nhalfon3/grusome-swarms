# GRU + CBS + commR 5, no jamming. Same settings as the team GNN baseline.
source ~/scratch/magat_pathplanning/env.sh

DATA=Data/FullCBS_R5
CONFIG=configs/gru_cbs_r5.json
TB_NAME=GRU_K3_CBS_R5_maskpad_100ep

MODEL_FLAGS="--map_density 1 --map_w 20 --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 --commR 5 --GSO_mode dist_GSO --guidance Project_G --CNN_mode Default --batch_numAgent --use_GRU"

TRAIN_FLAGS="--load_num_validset 200 --update_valid_set 1000 --update_valid_set_epoch 100 --threshold_SuccessRate 90 --default_actionSelect --test_num_processes 2 --gru_batch_size 16 --tb_ExpName $TB_NAME"

EXP=Data/experiments/dcpOE_map20x20_rho1_10Agent/K3_HS0
latest_id() { ls $EXP 2>/dev/null | sort -n | tail -1; }   # newest trained model's ID

# Kills cbs/ecbs processes that run past a time limit (seconds) or memory limit (KB)
start_watchdog() {
  ( while true; do
      ps -u "$(id -u)" -o pid=,etimes=,rss=,comm= | awk -v t="$1" -v m="$2" '($4=="cbs" || $4=="ecbs") && ($2>t || $3>m) {print "watchdog: killing", $4, $1; system("kill " $1)}'
      sleep 5
    done ) &
  WATCHDOG=$!
  trap 'kill $WATCHDOG 2>/dev/null' EXIT
}