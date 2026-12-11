#!/bin/bash
#SBATCH --job-name=mast3r-gpu-test
#SBATCH --partition=klab1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/gpu_test_%j.out
#SBATCH --error=logs/gpu_test_%j.err

echo "===== Job Information ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo

echo "===== GPU Information ====="
nvidia-smi
echo

echo "===== Python / PyTorch Test ====="
/exps/umemura/conda_envs/mast3r/bin/python - <<'PY'
import torch
import torchvision
import faiss
import asmk

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("FAISS:", faiss.__version__)
print("ASMK: OK")
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")

    x = torch.randn(1000, 1000, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("GPU computation: OK")
else:
    print("ERROR: CUDA is not available!")
    raise RuntimeError("CUDA initialization failed")
PY

echo
echo "===== Test Completed ====="
