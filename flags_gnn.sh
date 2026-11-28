# Settings for GNN + CBS + commR 5 with zone jamming.
# Matches the team's "GNN Baseline Runbook (100 Epochs)", plus jamming.
source ~/scratch/magat_pathplanning/env.sh

DATA=Data/FullCBS_R5                         # this run's maps, solutions and dataset
CONFIG=configs/gnn_cbs_r5_jam.json           # copy of dcp_OE_Random.json, 100 epochs
TB_NAME=GNN_K3_CBS_R5_zonejam_100ep

# Model: same as the baseline (GNN, K=3, commR 5, CNN_mode Default)
MODEL_FLAGS="--map_density 1 --map_w 20 --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 \
  --commR 5 --GSO_mode dist_GSO --guidance Project_G --CNN_mode Default --batch_numAgent"

# Jamming during training: three random zones of radius 3 cells
JAM_FLAGS="--jam_mode zone --jam_num_zones 3 --jam_zone_radius 3"

# Training: same validation settings as the baseline, plus --jam_train
TRAIN_FLAGS="--load_num_validset 200 --update_valid_set 1000 --update_valid_set_epoch 100 \
  --threshold_SuccessRate 90 --default_actionSelect --test_num_processes 2 \
  --tb_ExpName $TB_NAME --jam_train $JAM_FLAGS"

EXP=Data/experiments/dcpOE_map20x20_rho1_10Agent/K3_HS0
latest_id() { ls $EXP 2>/dev/null | sort -n | tail -1; }   # newest trained model's ID

# Watchdog from the baseline runbook: kills your cbs/ecbs processes that run past
# a time limit (seconds) or memory limit (KB), which the timeout sometimes leaves behind.
start_watchdog() {
  ( while true; do
      ps -u "$(id -u)" -o pid=,etimes=,rss=,comm= | \
        awk -v t="$1" -v m="$2" '($4=="cbs" || $4=="ecbs") && ($2>t || $3>m) {print "watchdog: killing", $4, $1; system("kill " $1)}'
      sleep 5
    done ) &
  WATCHDOG=$!
  trap 'kill $WATCHDOG 2>/dev/null' EXIT
}
