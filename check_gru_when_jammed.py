#!/usr/bin/env python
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

loads the trained GNN from --gru_init_from and a few real training cases, then checks:
  1. only the GRU parts can train (the GNN is frozen)
  2. training loop runs on a few cases and leaves the GNN untouched if --gru_train_gnn is set 
"""
import glob
import logging
import os
import sys
import types
import torch
from torch.utils.data import DataLoader
import utils.config as config_utils

# Build the config exactly as main.py does
config_utils.create_dirs = lambda dirs: None
config_utils.setup_logging = lambda log_dir: None
import main as main_module                                      

captured = {}

class _Capture:
    def __init__(self, config):
        captured["config"] = config
    def run(self):
        pass
    def finalize(self):
        pass

main_module.DecentralPlannerAgentLocalWithOnlineExpert = _Capture
main_module.main()
config = captured["config"]
config.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
from agents.decentralplannerlocal_OnlineExpert import DecentralPlannerAgentLocalWithOnlineExpert as Agent  # noqa: E402
from graphs.models.decentralplanner import DecentralPlannerNet                       # noqa: E402
from graphs.models.decentralplanner_GRU_jammed import DecentralPlannerNetJamGRU      # noqa: E402
from dataloader.sequence_dataset import SequenceDataset, pad_collate                 # noqa: E402
logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("check")
failures = []

def check(ok, message):
    print("  {}  {}".format("PASS" if ok else "FAIL", message))
    if not ok:
        failures.append(message)

def run_case(model, gnn, X, G, M, J, steps=20):
    """Run both models over the first steps of a batch. Returns the largest output
    difference for robots that were not jammed and for robots that were."""
    model.eval()
    model.reset_memory()
    N = X.shape[2]
    worst_free, worst_jammed, n_jammed = 0.0, 0.0, 0
    with torch.no_grad():
        for t in range(min(X.shape[1], steps)):
            b = int(M[:, t].sum().item())
            if b == 0:
                break
            g = G[:b, t].to(config.device)
            gnn.addGSO(g.clone())
            ref = gnn(X[:b, t])
            model.keep_memory_rows(b * N)
            model.set_jam_mask(J[:b, t])
            model.addGSO(g.clone())
            out = model(X[:b, t])
            diff = (out - ref).abs().max(dim=1)[0].cpu()
            jammed = J[:b, t].reshape(-1)
            if (~jammed).any():
                worst_free = max(worst_free, diff[~jammed].max().item())
            if jammed.any():
                worst_jammed = max(worst_jammed, diff[jammed].max().item())
                n_jammed += int(jammed.sum())
    model.reset_memory()
    return worst_free, worst_jammed, n_jammed

print("\nChecking the GNN + GRU-when-jammed model on {}".format(config.device))
if not config.gru_when_jammed:
    sys.exit("Pass --gru_when_jammed (jam_flags.sh adds it when MODEL=gru).")
if not os.path.isfile(config.gru_init_from):
    sys.exit("Trained GNN not found: {}".format(config.gru_init_from))

# plain GNN
gnn = DecentralPlannerNet(config)
gnn.load_state_dict(torch.load(config.gru_init_from, map_location="cpu")["state_dict"])
gnn.to(config.device).eval()
# GRU
model = DecentralPlannerNetJamGRU(config)
Agent.setup_gru_when_jammed(types.SimpleNamespace(config=config, model=model, logger=log))
model.to(config.device)

print("1. Which weights train")
trainable = [n for n, p in model.named_parameters() if p.requires_grad]
check(len(trainable) > 0 and all(n.startswith(("gru.", "jam_proj.")) for n in trainable),
      "only gru.* and jam_proj.* train ({} tensors)".format(len(trainable)))
model.train()
check(not any(m.training for part in model.gnn_modules() for m in part.modules()),
      "in training mode the frozen GNN stays in evaluation mode (BatchNorm, dropout)")

paths = sorted(glob.glob(os.path.join(config.data_root, "*", "*", "train", "*.mat")))[:12]
if not paths:
    sys.exit("No training cases found under {}".format(config.data_root))
dataset = SequenceDataset(types.SimpleNamespace(data_paths=paths), config)
loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=pad_collate)
X, Y, G, M, J = next(iter(loader))
print("   (using {} cases; {} of {} robot-steps jammed in the first batch)".format(
    len(paths), int(J.sum()), int(M.sum()) * X.shape[2]))
check(bool(J.any()), "some robots are jammed in the sample cases")
print("2. Before training")
free, jammed, _ = run_case(model, gnn, X, G, M, J)
check(free < 1e-5 and jammed < 1e-5,
      "every robot acts exactly like the GNN (largest difference {:.2e})".format(max(free, jammed)))
print("3. A few steps of the real training loop")
gnn_before = {k: v.clone() for k, v in model.state_dict().items()
              if not k.startswith(("gru.", "jam_proj."))}
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
fake_agent = types.SimpleNamespace(
    model=model, optimizer=optimizer, config=config, logger=log,
    summary_writer=types.SimpleNamespace(add_scalar=lambda *a, **k: None),
    current_epoch=0, current_iteration=0,
    data_loader=types.SimpleNamespace(train_loader=loader))
Agent.train_one_epoch_GRU(fake_agent)
check(fake_agent.current_iteration > 0, "training loop ran ({} batches)".format(fake_agent.current_iteration))
changed = [k for k, v in model.state_dict().items() if k in gnn_before and not torch.equal(v, gnn_before[k])]
check(not changed, "GNN weights and BatchNorm statistics unchanged" +
      ("" if not changed else " (changed: {})".format(", ".join(changed[:5]))))
check(model.jam_proj.weight.abs().sum().item() > 0, "the GRU part learned something (jam_proj is no longer zero)")
print("4. After training")
free, jammed, n = run_case(model, gnn, X, G, M, J)
check(free < 1e-5, "robots that are not jammed still act exactly like the GNN (largest difference {:.2e})".format(free))
check(n > 0 and jammed > 1e-6, "jammed robots now act differently ({} jammed robot-steps, largest difference {:.3f})".format(n, jammed))
print("\n{}\n".format("All checks passed." if not failures else
                      "{} check(s) FAILED: {}".format(len(failures), "; ".join(failures))))
sys.exit(1 if failures else 0)
