module load anaconda3
eval "$(conda shell.bash hook)"
conda activate ~/scratch/magat-env
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd ~/scratch/magat_pathplanning
