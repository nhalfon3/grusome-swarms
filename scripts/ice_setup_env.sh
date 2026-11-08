#!/usr/bin/env bash
# GRUsome Swarms: build the Python environment for the original GNN code on PACE ICE.
# Run once per person, on an ICE node (any node; the GPU is only needed for the last check).
# Tested Oct 27 2026 on an A100 80GB node.
set -eo pipefail   # no -u: conda's activation scripts use unset variables
# 'module' is not always defined in non-interactive scripts
type module >/dev/null 2>&1 || source /etc/profile

module load anaconda3/2023.03

# Keep conda envs and package caches in scratch (home is only 30 GB).
mkdir -p ~/scratch/conda/envs ~/scratch/conda/pkgs ~/scratch/grusome/data ~/scratch/grusome/experiments
conda config --add envs_dirs ~/scratch/conda/envs
conda config --add pkgs_dirs ~/scratch/conda/pkgs

if ! conda env list | grep -q "^magat "; then
  conda create -n magat python=3.8 -y
fi

# 'conda activate' needs the shell hook inside a script.
eval "$(conda shell.bash hook)"
conda activate magat

# PyTorch 1.7.1 built for CUDA 11.0: the newest torch this code runs on, and it supports the A100.
pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 -f https://download.pytorch.org/whl/torch_stable.html

# numpy<1.24 (np.int / np.bool were removed in 1.24) and drawSvg<2 (old API) are required.
pip install "numpy<1.24" "drawSvg<2" easydict matplotlib scipy scikit-image scikit-learn \
  tensorboardX seaborn opencv-python-headless pyyaml hashids==1.3.1 torchsummaryX==1.3.0

python -c "import numpy, cv2, drawSvg, cairocffi, torch; print('numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

# GPU compute check (only meaningful on a GPU node).
python -c "import torch; x=torch.randn(2000,2000,device='cuda'); print(torch.cuda.get_device_name(0), (x@x).sum().item())" \
  || echo "No usable GPU here; run this check again on an A100 node."
