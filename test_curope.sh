#!/bin/bash
#SBATCH --output=logs/test_curope_%j.out
#SBATCH --error=logs/test_curope_%j.err

set -e

export PATH=/exps/umemura/conda_envs/mast3r/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda

cd /exps/umemura/mast3r/dust3r/croco/models/curope

echo "===== Python ====="
which python

echo "===== CUDA RoPE2D Test ====="
python -c "import sys; print(sys.executable); import torch; print('PyTorch:', torch.__version__); import curope; print('CUDA RoPE2D: OK')"