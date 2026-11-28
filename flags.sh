source ~/scratch/magat_pathplanning/env.sh
MODEL_FLAGS="--map_density 1 --map_w 20 --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 \
  --commR 7 --GSO_mode dist_GSO --guidance Project_G --CNN_mode ResNetLarge_withMLP \
  --batch_numAgent --nAttentionHeads 1 --attentionMode KeyQuery"
# Zone jamming used for training: three random zones of radius 3 cells per sample
JAM_FLAGS="--jam_mode zone --jam_num_zones 3 --jam_zone_radius 3"
TRAIN_FLAGS="--load_num_validset 1000 --update_valid_set 1000 --update_valid_set_epoch 100 \
  --threshold_SuccessRate 90 --default_actionSelect --test_num_processes 4 --tb_ExpName MAGAT_10pct_zonejam \
  --jam_train $JAM_FLAGS"
EXP=Data/experiments/dcpOEGAT_map20x20_rho1_10Agent/K3_HS0_P1
latest_id() { ls $EXP | sort -n | tail -1; }   # newest trained model's ID