source ~/scratch/magat_pathplanning/flags_gru.sh
TB_NAME=GRU_K3_CBS_R5_zonejam3r5_100ep
JAM_FLAGS="--jam_mode zone --jam_num_zones 3 --jam_zone_radius 5"
TRAIN_FLAGS="$TRAIN_FLAGS --jam_train $JAM_FLAGS --tb_ExpName $TB_NAME"
