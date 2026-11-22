# GNN baseline (K=3, commR 5, 20x20, 10 robots, CBS expert)

Run by Austin on PACE ICE (V100). Run ID 1794630413.

## Data
- 28,863 of 30,000 cases solved by CBS (20 s timeout, 96%)
- Split by map: 20,167 train / 4,345 valid / 4,351 test

## Training
- 300 epochs, about 2 min per training epoch, about 11.5 h GPU total across 2 sessions
- Validation plateaued at about 93-98% from around epoch 12; best validation at epoch 21 (97.5% on 200 cases)

## Test set (4,351 unseen cases)
| Metric | Best (epoch 21) | Final (epoch 300) |
|---|---|---|
| Success rate | 96.0% | 95.1% |
| Makespan vs CBS | +13.8% | +11.7% |
| Flowtime vs CBS | +7.95% | +6.15% |
| Collision shielding fired | 72.7% | 58.1% |
| Failed with shielding involved | 3.84% | 3.86% |

Longer training improved path quality and reduced collision attempts but not success rate.
About 50-100 epochs is likely enough for GRU comparison runs.

## Files
- `config.json`: training config (data paths point to my ICE scratch)
- `full_run_test.txt`, `full_run_test_final.txt`: raw test metrics
- `success_rates_by_check.txt`: every success rate logged during training, validation and training-set checks alternating (the order shifts once, at the session boundary)
