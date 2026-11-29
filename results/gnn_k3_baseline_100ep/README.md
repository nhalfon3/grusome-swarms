# GNN baseline, 100 epochs (K=3, commR 5, 20x20, 10 robots, CBS expert)

Run ID 1795392262, V100. Same data and settings as results/gnn_k3_baseline, with max_epoch 100.
Best checkpoint: epoch 41 (97.5% on 200 validation cases).

## Test set (4,351 unseen cases)
| Metric | Best (epoch 41) | Final (epoch 100) |
|---|---|---|
| Success rate | 95.6% | 95.5% |
| Makespan vs CBS | +13.1% | +11.5% |
| Flowtime vs CBS | +6.8% | +6.2% |
| Collision shielding fired | 65.7% | 59.6% |
| Failed with shielding involved | 3.88% | 3.75% |

Matches the 300-epoch run (96.0% best, 95.1% final) within noise in a third of the training time.
Longer training improves path quality, not success. This is the baseline for the GRU comparison.
