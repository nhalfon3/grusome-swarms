#!/usr/bin/env bash
# GRUsome Swarms: build the CBS/ECBS expert planners (libMultiRobotPlanning) on PACE ICE
# and copy them into onlineExpert/ and offlineExpert/.
#
# Why this exists: the cbs/ecbs files in the original repo were compiled against
# libyaml-cpp 0.5, which ICE does not have. We rebuild from source with conda's compiler.
# ICE's default gcc/12.3.0 module must be unloaded: its older libstdc++ cannot run
# conda's Boost (error: GLIBCXX_3.4.32 not found).
#
# Each person runs this themselves. The programs load libraries from YOUR 'mrp' env,
# so never commit the compiled files and never delete the 'mrp' env.
# Run from the repo root:  bash scripts/ice_build_expert.sh
set -eo pipefail   # no -u: conda's activation scripts use unset variables
# 'module' is not always defined in non-interactive scripts
type module >/dev/null 2>&1 || source /etc/profile

REPO="$(cd "$(dirname "$0")/.." && pwd)"
module load anaconda3/2023.03
module unload mvapich2 gcc 2>/dev/null || true

eval "$(conda shell.bash hook)"
if ! conda env list | grep -q "^mrp "; then
  conda create -n mrp -c conda-forge cmake make cxx-compiler yaml-cpp libboost-devel -y
fi
conda activate mrp

SRC=~/scratch/libMultiRobotPlanning
[ -d "$SRC" ] || git clone https://github.com/whoenig/libMultiRobotPlanning.git "$SRC"
rm -rf "$SRC/build" && mkdir -p "$SRC/build" && cd "$SRC/build"

cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DCMAKE_C_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
make -j8 cbs ecbs mapf_prioritized_sipp

# Check: every library should come from the mrp env.
ldd ./cbs | grep -E "stdc|yaml|boost"

# Quick solve test on a small sample (crowded samples can run for a very long time).
timeout 60 ./cbs -i ../benchmark/8x8_obst12/map_8by8_obst12_agents4_ex0.yaml -o test_out.yaml
head -3 test_out.yaml

for d in onlineExpert offlineExpert; do
  for p in cbs ecbs mapf_prioritized_sipp; do
    [ -f "$REPO/$d/$p" ] && [ ! -f "$REPO/$d/$p.old" ] && mv "$REPO/$d/$p" "$REPO/$d/$p.old"
    cp "$SRC/build/$p" "$REPO/$d/"
  done
done
echo "Installed cbs, ecbs, mapf_prioritized_sipp into onlineExpert/ and offlineExpert/."
