#!/bin/bash
#SBATCH --job-name=mast3r-load
#SBATCH --output=logs/model_load_%j.out
#SBATCH --error=logs/model_load_%j.err

set -e

cd /exps/umemura/mast3r

export PATH=/exps/umemura/conda_envs/mast3r/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export PYTHONUNBUFFERED=1

echo "===== Job Information ====="
echo "Node: $(hostname)"
which python
nvidia-smi

echo "===== Model Loading Test ====="

python - <<'PY'
import torch
import mast3r.utils.path_to_dust3r
from mast3r.model import AsymmetricMASt3R

checkpoint = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA RoPE2D: OK")

assert torch.cuda.is_available(), "CUDA is unavailable!"

device = "cuda"

print("Loading MASt3R model...")
model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device)
model.eval()

torch.cuda.synchronize()

print("Model loaded successfully!")
print("GPU:", torch.cuda.get_device_name(0))
print("Allocated GPU memory:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
print("Model parameters:",
      sum(p.numel() for p in model.parameters()) / 1e6, "Million")

PY

echo "===== Test Completed ====="