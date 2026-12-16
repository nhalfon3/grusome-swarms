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
GNN planner that only uses a GRU memory while a robot is jammed.
"""
import torch
import torch.nn as nn

from graphs.models.decentralplanner import DecentralPlannerNet

class DecentralPlannerNetJamGRU(DecentralPlannerNet):
    def __init__(self, config):
        super().__init__(config)              
        size = self.F[-1]                      
        self.gru = nn.GRUCell(size, size)
        self.jam_proj = nn.Linear(size, size)
        nn.init.zeros_(self.jam_proj.weight)   
        nn.init.zeros_(self.jam_proj.bias)
        self.freeze_gnn = not getattr(config, 'gru_train_gnn', False)
        self.h = None                    
        self.jam_mask = None                  

# ---------------------------------------------------------------------------
# GNN parts and freezing 
# ---------------------------------------------------------------------------

    def gnn_modules(self):
        return [self.ConvLayers, self.compressMLP, self.GFL, self.actionsMLP]
    def freeze_gnn_weights(self):
        """Stop the GNN's weights from training (only gru and jam_proj learn)."""
        for module in self.gnn_modules():
            for p in module.parameters():
                p.requires_grad = False
    def train(self, mode=True):
        """Training mode for the GRU parts, but a frozen GNN stays in evaluation mode
        so its BatchNorm statistics and dropout behave exactly as in the trained GNN."""
        super().train(mode)
        if mode and self.freeze_gnn:
            for module in self.gnn_modules():
                module.eval()
        return self
# ---------------------------------------------------------------------------
# memory and jamming state 
# ---------------------------------------------------------------------------
    def reset_memory(self):
        self.h = None
        self.jam_mask = None                   # set again at every step of the next case
    def keep_memory_rows(self, n_rows):
        """Keep the memory of the first n_rows robots only (training: cases that
        have ended are always last, because batches are sorted longest first)."""
        if self.h is not None and self.h.shape[0] > n_rows:
            self.h = self.h[:n_rows]
    def set_jam_mask(self, mask):
        """mask: which robots are jammed this step, any shape that flattens to B*N
        (numpy array or tensor, bool or 0/1). None = nobody is jammed."""
        if mask is None:
            self.jam_mask = None
        else:
            self.jam_mask = torch.as_tensor(mask).reshape(-1).float()
# ---------------------------------------------------------------------------
# forward pass 
# ---------------------------------------------------------------------------
    def forward(self, inputTensor):
        (B, N, C, W, H) = inputTensor.shape
        x = inputTensor.reshape(B * N, C, W, H).to(self.config.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_gnn):
            x = self.ConvLayers(x)
            x = x.view(x.size(0), -1)
            x = self.compressMLP(x)                                        # (B*N) x F
            x = x.reshape(B, N, self.numFeatures2Share).permute(0, 2, 1)   # B x F x N
            for l in range(self.L):
                self.GFL[2 * l].addGSO(self.S)
            x = self.GFL(x)                                                # B x G x N
            x = x.permute(0, 2, 1).reshape(B * N, -1)                      # (B*N) x G
        if self.h is None or self.h.shape != x.shape:
            self.h = torch.zeros_like(x)
        self.h = self.gru(x, self.h)
        # Use the memory only for jammed robots.
        if self.jam_mask is None or self.jam_mask.numel() != B * N:
            jammed = torch.zeros(B * N, 1, device=x.device)
        else:
            jammed = self.jam_mask.to(x.device).view(B * N, 1)
        features = x + jammed * self.jam_proj(self.h)
        return self.actionsMLP(features)                                
