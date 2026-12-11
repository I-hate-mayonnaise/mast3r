#!/bin/bash
#SBATCH --partition=klab1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/curope_%j.out
#SBATCH --error=logs/curope_%j.err

cd /exps/umemura/mast3r/dust3r/croco/models/curope

export CUDA_HOME=/usr/local/cuda
export PATH=/exps/umemura/conda_envs/mast3r/bin:$PATH

echo "===== CUDA ====="
nvcc --version

echo "===== PyTorch ====="
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"

echo "===== Build curope ====="
python setup.py build_ext --inplace

echo "===== Build finished ====="