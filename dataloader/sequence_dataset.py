"""
                       -=[o]=-
                      ·       ·
              -=[o]=-           -=[o]=-
             ·                         ·
     -=[o]=-                             -=[o]=-

   ██████  ███████  ██    ██
  ██       ██    ██ ██    ██
  ██   ███ ███████  ██    ██  ▄▀▀▀ ▄▀▀▄ █▀▄▀▄ ▄▀▀▄
  ██    ██ ██   ██  ██    ██   ▀▀▄ █  █ █ █ █ █▀▀▀
   ██████  ██    ██  ██████   ▀▀▀   ▀▀  ▀ ▀ ▀  ▀▀▀
Training data for the GRU model: one item = one whole case, every time step in order.

With --jam_train, each case's communication graphs are jammed the same way the
original per-step loader does it (utils.jamming.jam_gso). Each item also says which
robots were jammed at each step, for the model that only uses its GRU while jammed.
"""
import numpy as np
import scipy.io as sio
import torch
from torch.utils import data

from utils.jamming import jamming_enabled, jam_gso, sample_zones

# True: one set of jamming zones per case, held for every step (matches testing).
# False: new zones at every step
FIXED_ZONES_PER_CASE = True


class SequenceDataset(data.Dataset):
    def __init__(self, step_dataset, config=None):
        self.case_paths = sorted(set(step_dataset.data_paths))
        self.config = config

    def __len__(self):
        return len(self.case_paths)

    def __getitem__(self, index):
        d = sio.loadmat(self.case_paths[index])
        T = min(d['inputTensor'].shape[0], d['target'].shape[0], d['GSO'].shape[0])
        x = torch.from_numpy(d['inputTensor'][:T]).float()   # T x N x 3 x 11 x 11 (what each robot sees)
        y = torch.from_numpy(d['target'][:T]).long()         # T x N x 5 (expert's move, one-hot)
        gso = d['GSO'][:T]                                   # T x N x N (who can talk to whom)
        jammed = np.zeros(gso.shape[:2], dtype=bool)         # T x N (who is jammed)

        if self.config is not None and jamming_enabled(self.config, training=True):
            rng = np.random.default_rng()  
            zones = None
            if FIXED_ZONES_PER_CASE and getattr(self.config, 'jam_mode', 'none') == 'zone':
                zones = sample_zones(self.config, rng)
            steps = [jam_gso(gso[t], self.config, rng, positions=d['inputState'][t], zones=zones)
                     for t in range(T)]
            gso = np.stack([g_t for g_t, _ in steps])
            jammed = np.stack([j_t for _, j_t in steps])
        g = torch.from_numpy(gso).float()
        j = torch.from_numpy(jammed)
        return x, y, g, j


def pad_collate(batch):
    """Stack cases of different lengths. Short cases are padded with zeros;
    M marks which steps are real (True) and which are padding (False), and
    J which robots are jammed at each step."""
    batch = sorted(batch, key=lambda item: item[0].shape[0], reverse=True)  # longest case first
    T = max(x.shape[0] for x, _, _, _ in batch)
    B = len(batch)
    _, N, C, W, H = batch[0][0].shape
    X = torch.zeros(B, T, N, C, W, H)
    Y = torch.zeros(B, T, N, 5, dtype=torch.long)
    G = torch.zeros(B, T, N, N)
    M = torch.zeros(B, T, dtype=torch.bool)
    J = torch.zeros(B, T, N, dtype=torch.bool)
    for i, (x, y, g, j) in enumerate(batch):
        t = x.shape[0]
        X[i, :t], Y[i, :t], G[i, :t], M[i, :t], J[i, :t] = x, y, g, True, j
    return X, Y, G, M, J