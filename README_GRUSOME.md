# GRUsome Swarms: working notes

Our fork of `proroklab/magat_pathplanning`, used to reproduce the GNN planner from
Li et al., "Graph Neural Networks for Decentralized Multi-Robot Path Planning" (IROS 2020)
and extend it with a GRU and communication-loss experiments.

## What changed from the original repo

| Change | Why |
|---|---|
| Commented out every `os.system("taskset ...")` line | Pinned the process to CPU cores on the authors' server |
| `onlineExpert/ECBS_onlineExpert.py` calls `cbs` instead of `ecbs -w 1.1` | Match the paper, which used CBS. File and folder names still say ECBS because other code expects them |
| `offlineExpert/CasesSolver_cropfromMap_fixedLength.py`: new `--num_processes` option | Worker count was hard-coded to 1 |
| Removed the compiled `cbs`/`ecbs`/`sipp` programs from git, added them to `.gitignore` | The originals don't run on ICE; each person builds their own |
| Added `scripts/ice_setup_env.sh` and `scripts/ice_build_expert.sh` | Repeatable setup on PACE ICE |

## One-time setup on ICE (per person)

```bash
bash scripts/ice_setup_env.sh      # Python 3.8 + torch 1.7.1 env called 'magat'
bash scripts/ice_build_expert.sh   # builds cbs/ecbs into onlineExpert/ and offlineExpert/
```

Use an **A100** node. torch 1.7.1 does not run on H100, H200 or Blackwell.

## Data pipeline (tested end to end on Nov 5, CPU, small scale)

Run from `offlineExpert/` with the `magat` env active. `$DATA` is a folder in scratch,
for example `~/scratch/grusome/data`.

```bash
# 1. Source maps: makes --num_dataset maps (one per count, not per case), 100x100,
#    each cell an obstacle with probability --map_density.
python Generate_cropmap.py --random_map --gen_CasePool --gen_map_type random \
  --map_width 100 --map_density 0.1 --map_complexity 0.002 --num_agents 50 \
  --num_dataset 600 --num_caseSetup_pEnv 50 --path_save $DATA/maps

# 2. Cases + CBS: crops a 20x20 window from each source map, places 10 robots
#    (start-goal distance >= 10), solves with CBS. Uses num_dataset/num_caseSetup_pEnv maps.
python CasesSolver_cropfromMap_fixedLength.py --loadmap_TYPE random --random_map --gen_CasePool \
  --chosen_solver CBS --map_width 20 --map_density 0.1 --map_complexity 0.005 --num_agents 10 \
  --num_dataset 30000 --num_caseSetup_pEnv 50 --timeout 20 --num_processes 14 \
  --path_save $DATA/solutions --path_loadSourceMap $DATA/maps/map100x100_density_p1

# 3. Split by map ID into train / test / valid and build training tensors.
#    Maps [div_train_IDMap, div_test_IDMap) -> train, [div_test_IDMap, div_valid_IDMap) -> test,
#    [div_valid_IDMap, maxNum_Map) -> valid. div_train/div_test/div_valid must not exceed the
#    number of SOLVED cases in each range, or worker threads die silently.
#    About 1 in 9 cases fails at 10% density, so count first (prints solved cases per range):
#    O=$DATA/solutions/map20x20_density_p1/10_Agent/output_CBS
#    ls $O | sed 's/.*IDMap\([0-9]*\).*/\1/' | awk '{m=$1+0; if(m<420)a++; else if(m<510)b++; else c++} END{print "train",a,"test",b,"valid",c}'
#    The numbers below are placeholders: replace them with those counts.
python DataGen_Transformer_split_IDMap.py --num_agents 10 --map_w 20 --map_density 0.1 \
  --chosen_solver CBS --div_train <train count> --div_valid <valid count> --div_test <test count> \
  --div_train_IDMap 0 --div_test_IDMap 420 --div_valid_IDMap 510 --maxNum_Map 600 \
  --solCases_dir $DATA/solutions --dir_SaveData $DATA/dataset --guidance Project_G --commR 5
```

## Training

Point `data_root` in a copy of `configs/dcp_OE_Random.json` at `$DATA/dataset`
and `save_data` at `~/scratch/grusome/experiments`. Note that training takes
`--map_density 1` (an integer folder label, "density_p1") while the data scripts take `0.1`.

```bash
python main.py configs/<your copy>.json --mode train --map_density 1 --map_w 20 \
  --nGraphFilterTaps 3 --num_agents 10 --trained_num_agents 10 --commR 5 \
  --load_num_validset 200 --update_valid_set 1000 --update_valid_set_epoch 100 \
  --threshold_SuccessRate 90 --GSO_mode dist_GSO --default_actionSelect \
  --guidance Project_G --CNN_mode Default --batch_numAgent --test_num_processes 2 \
  --tb_ExpName GNN_K3_baseline
```

`--commR 5` matches the GNN paper (r_COMM = 5, r_FOV = 4). The repo default is 7, which the
later MAGAT paper used. Whatever we choose, use the same value in step 3 and in training.

## Known gotchas

- Most CBS failures are cases where a robot's goal is walled off inside the 20x20 crop.
  CBS can never solve these and runs until the timeout, so the timeout sets the cost of
  data generation. Solved cases take milliseconds.
- `DataGen_Transformer_split_IDMap.py` swallows all errors in its worker threads. Always
  count the `.mat` files it writes in `train/`, `valid/` and `test/`.
- The public repo has `--LSTM_seq_len` options but no sequence data loader: training
  samples are single shuffled timesteps. A GRU needs ordered sequences, so we have to add that.
