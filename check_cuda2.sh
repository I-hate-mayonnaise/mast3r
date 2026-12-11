#!/bin/bash
#SBATCH --job-name=check-cuda2
#SBATCH --partition=klab1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/cuda2_%j.out
#SBATCH --error=logs/cuda2_%j.err

echo "===== CUDA PATH ====="
readlink -f /usr/local/cuda
ls -l /usr/local/cuda/bin/nvcc
ls -l /usr/local/cuda-13.4/bin/nvcc

echo "===== NVCC VERSION ====="
/usr/local/cuda/bin/nvcc --version

echo "===== ENVIRONMENT PYTHON ====="
/exps/umemura/conda_envs/mast3r/bin/python -c "
import torch
from torch.utils.cpp_extension import CUDA_HOME
print('Python:', __import__('sys').executable)
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('CUDA_HOME:', CUDA_HOME)
print('GPU:', torch.cuda.get_device_name(0))
"

