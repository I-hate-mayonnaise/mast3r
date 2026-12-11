#!/bin/bash
#SBATCH --job-name=check-cuda
#SBATCH --partition=klab1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/cuda_%j.out
#SBATCH --error=logs/cuda_%j.err

echo "===== NODE ====="
hostname

echo "===== NVCC ====="
which nvcc
nvcc --version

echo "===== CUDA DIRECTORIES ====="
ls -ld /usr/local/cuda* /opt/cuda* 2>/dev/null

echo "===== PYTORCH CUDA ====="
source /home/umemura/miniconda3/etc/profile.d/conda.sh
conda activate /exps/umemura/conda_envs/mast3r

python -c "import torch; from torch.utils.cpp_extension import CUDA_HOME; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA_HOME:', CUDA_HOME); print('Available:', torch.cuda.is_available())"
