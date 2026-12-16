# Settings for the jamming runs. Edit this file, then launch with jam_run_all.sh.
# Each chain keeps the settings it was launched with, so you can edit this file
# and launch another run while the first one is still going.

RUN_NAME=jamming_run     # everything a run saves goes to Data/$RUN_NAME
                         # (or give the name when launching: bash jam_run_all.sh gru my_name)

# Jammers, for training and for the matching test
JAM_ZONES=5              # number of jammers
JAM_R=3                  # jammer radius in cells
JAM_P=0.5                # chance each step that a robot inside a zone is cut off (1 = always)

# Jammed test settings, as ZONES:RADIUS:PROB. A no-jamming test is always added.
TEST_JAM="$JAM_ZONES:$JAM_R:$JAM_P $JAM_ZONES:$JAM_R:1"

# GNN run: train with jamming (1) or without (0)
GNN_JAM_TRAIN=1

# GRU run: the trained GNN it builds on (frozen)
GNN_CKPT=Data/pretrained/gnn_model_best.pth.tar
