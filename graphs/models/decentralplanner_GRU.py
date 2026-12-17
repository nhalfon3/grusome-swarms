"""
GNN planner with a GRU memory per robot.

Same network as decentralplanner.py (CNN -> compressMLP -> graph filter -> action MLP),
but a GRU cell sits between the graph filter and the action MLP. Each robot keeps a
hidden state h (its "memory") from one time step to the next. All robots share the
same GRU weights; each robot has its own row of h, so the planner stays decentralized.

Call reset_memory() at the start of every new case (episode).
"""
import torch
import torch.nn as nn

from graphs.models.decentralplanner import DecentralPlannerNet


class DecentralPlannerNetGRU(DecentralPlannerNet):
    def __init__(self, config):
        super().__init__(config)               # build CNN, compressMLP, GFL, actionsMLP exactly as before
        size = self.F[-1]                      # graph filter output size (128); actionsMLP expects this size
        self.gru = nn.GRUCell(size, size)
        self.h = None                          # memory; created on the first step of each case

    def reset_memory(self):
        self.h = None

    def keep_memory_rows(self, n_rows):
        """Keep the memory of the first n_rows robots only (training: cases that
        have ended are always last, because batches are sorted longest first)."""
        if self.h is not None and self.h.shape[0] > n_rows:
            self.h = self.h[:n_rows]

    def forward(self, inputTensor):
        (B, N, C, W, H) = inputTensor.shape
        x = inputTensor.reshape(B * N, C, W, H).to(self.config.device)

        # what each robot sees
        x = self.ConvLayers(x)
        x = x.view(x.size(0), -1)
        x = self.compressMLP(x)                                    # (B*N) x F

        # what each robot hears from its neighbours (graph filter over the communication graph)
        x = x.reshape(B, N, self.numFeatures2Share).permute(0, 2, 1)  # B x F x N
        for l in range(self.L):
            self.GFL[2 * l].addGSO(self.S)
        x = self.GFL(x)                                            # B x G x N
        x = x.permute(0, 2, 1).reshape(B * N, -1)                  # (B*N) x G

        # memory: combine this step's features with what the robot remembers
        if self.h is None or self.h.shape != x.shape:
            self.h = torch.zeros_like(x)
        self.h = self.gru(x, self.h)

        return self.actionsMLP(self.h)                             # (B*N) x 5 action scores
