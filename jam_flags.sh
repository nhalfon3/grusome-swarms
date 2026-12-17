# Settings every jamming job uses. jam_run_all.sh sets MODEL (gnn or gru) and the
# values from run_settings.sh; run by hand, it reads run_settings.sh itself.

# Environment: the one you named in GRUSOME_ENV, else the one already active,
# else ~/scratch/magat171-env. "module" is used only where it exists (e.g. PACE).
if [ -n "${GRUSOME_ENV:-}" ] || [ -z "${CONDA_PREFIX:-}" ] || [ "${CONDA_DEFAULT_ENV:-}" = base ]; then
  command -v module >/dev/null 2>&1 && module load anaconda3
  eval "$(conda shell.bash hook)"
  conda activate "${GRUSOME_ENV:-$HOME/scratch/magat171-env}"
fi
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Read run_settings.sh, then keep any value the launch passed in (jam_run_all.sh
# passes them all, so a running chain ignores later edits to run_settings.sh).
_launched=$(declare -p RUN_NAME JAM_ZONES JAM_R JAM_P GNN_JAM_TRAIN GNN_CKPT 2>/dev/null)
source ./run_settings.sh
eval "$_launched"
MODEL=${MODEL:-gru}

DATA=Data/FullCBS_R5                  # shared dataset (a link to your other folder's data)
SAVE=Data/$RUN_NAME                   # this run's models, results and TensorBoard files

# Same settings as the GRUSomes GNN baseline (K=3, commR 5, CBS data)
COMMON_FLAGS="--map_density 1 --map_w 20 --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 \
  --commR 5 --GSO_mode dist_GSO --guidance Project_G --CNN_mode Default --batch_numAgent --run_dir $RUN_NAME"
JAM_FLAGS="--jam_mode zone --jam_num_zones $JAM_ZONES --jam_zone_radius $JAM_R --jam_zone_prob $JAM_P"
VALID_FLAGS="--load_num_validset 200 --update_valid_set 1000 --update_valid_set_epoch 100 \
  --threshold_SuccessRate 90 --default_actionSelect --test_num_processes 2"

case $MODEL in
  gnn)  # the plain GNN, 100 epochs
    CONFIG=configs/gnn_cbs_r5_jam.json
    NET=dcpOE
    MODEL_FLAGS="$COMMON_FLAGS"
    if [ "${GNN_JAM_TRAIN:-1}" = 1 ]; then
      TRAIN_JAM="--jam_train $JAM_FLAGS"; TB_NAME=GNN_zonejam${JAM_ZONES}x${JAM_R}p${JAM_P}
    else
      TRAIN_JAM=""; TB_NAME=GNN_nojam
    fi
    TRAIN_FLAGS="$VALID_FLAGS --tb_ExpName $TB_NAME $TRAIN_JAM" ;;
  gru)  # frozen GNN + GRU used only while jammed, 50 epochs
    CONFIG=configs/gru_jam_cbs_r5.json
    NET=dcpOEjamGRU
    MODEL_FLAGS="$COMMON_FLAGS --use_GRU --gru_when_jammed"
    TB_NAME=GNNjamGRU_zonejam${JAM_ZONES}x${JAM_R}p${JAM_P}
    TRAIN_FLAGS="$VALID_FLAGS --gru_batch_size 16 --tb_ExpName $TB_NAME --jam_train $JAM_FLAGS \
  --gru_init_from $GNN_CKPT" ;;
  *) echo "MODEL must be gnn or gru, not '$MODEL'"; return 1 2>/dev/null || exit 1 ;;
esac

EXP=$SAVE/experiments/${NET}_map20x20_rho1_10Agent/K3_HS0
latest_id() { ls $EXP 2>/dev/null | sort -n | tail -1; }   # newest trained model's ID

# Kills cbs/ecbs processes that run past a time limit (seconds) or memory limit (KB)
start_watchdog() {
  ( while true; do
      ps -u "$(id -u)" -o pid=,etimes=,rss=,comm= | \
        awk -v t="$1" -v m="$2" '($4=="cbs" || $4=="ecbs") && ($2>t || $3>m) {print "watchdog: killing", $4, $1; system("kill " $1)}'
      sleep 5
    done ) &
  WATCHDOG=$!
  trap 'kill $WATCHDOG 2>/dev/null' EXIT
}
