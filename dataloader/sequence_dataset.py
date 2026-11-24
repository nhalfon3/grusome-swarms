"""
Training data for the GRU model: one item = one whole case, every time step in order.

The original loader returns single, shuffled time steps, which is fine for a model
without memory. A GRU has to see the steps of a case in order, so this loader returns
the full sequences, and pad_collate stacks cases of different lengths into a batch.
"""
import scipy.io as sio
import torch
from torch.utils import data


class SequenceDataset(data.Dataset):
    def __init__(self, step_dataset):
        # step_dataset is the original CreateDataset for 'train'. It lists every
        # (file, step) pair; each .mat file is one whole case, so keep each file once.
        self.case_paths = sorted(set(step_dataset.data_paths))

    def __len__(self):
        return len(self.case_paths)

    def __getitem__(self, index):
        d = sio.loadmat(self.case_paths[index])
        T = min(d['inputTensor'].shape[0], d['target'].shape[0], d['GSO'].shape[0])
        x = torch.from_numpy(d['inputTensor'][:T]).float()   # T x N x 3 x 11 x 11  (what each robot sees)
        y = torch.from_numpy(d['target'][:T]).long()         # T x N x 5            (expert's move, one-hot)
        g = torch.from_numpy(d['GSO'][:T]).float()           # T x N x N            (who can talk to whom)
        return x, y, g


def pad_collate(batch):
    """Stack cases of different lengths. Short cases are padded with zeros;
    mask marks which steps are real (True) and which are padding (False)."""
    T = max(x.shape[0] for x, _, _ in batch)
    B = len(batch)
    _, N, C, W, H = batch[0][0].shape
    X = torch.zeros(B, T, N, C, W, H)
    Y = torch.zeros(B, T, N, 5, dtype=torch.long)
    G = torch.zeros(B, T, N, N)
    M = torch.zeros(B, T, dtype=torch.bool)
    for i, (x, y, g) in enumerate(batch):
        t = x.shape[0]
        X[i, :t], Y[i, :t], G[i, :t], M[i, :t] = x, y, g, True
    return X, Y, G, M
